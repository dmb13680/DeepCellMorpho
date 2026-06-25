"""Masked Autoencoder for ITPN-Pixel using 5 channel HCI images."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierLoss(nn.Module):
    def __init__(
        self,
        use_l1_loss: bool = True,
        num_multimodal_modalities: int = 1,  # set to 1 for vanilla MAE, 6 for channel-agnostic MAE
    ) -> None:
        super().__init__()
        self.loss = (
            nn.L1Loss(reduction="none") if use_l1_loss else nn.MSELoss(reduction="none")
        )
        self.num_modalities = num_multimodal_modalities

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Convert input and target to float32 if they are in float16
        if input.dtype == torch.float16:
            input = input.to(torch.float32)
        if target.dtype == torch.float16:
            target = target.to(torch.float32)

        # input = reconstructed image, target = original image
        # flattened images from MAE are (B, H*W, C), so, here we convert to B x C x H x W (note we assume H == W)
        flattened_images = len(input.shape) == len(target.shape) == 3
        if flattened_images:
            B, H_W, C = input.shape
            H_W = H_W // self.num_modalities
            four_d_shape = (B, C * self.num_modalities, int(H_W**0.5), int(H_W**0.5))
            input = input.view(*four_d_shape)
            target = target.view(*four_d_shape)
        else:
            B, C, h, w = input.shape
            H_W = h * w

        if len(input.shape) != len(target.shape) != 4:
            raise ValueError(
                f"Invalid input shape: got {input.shape} and {target.shape}."
            )

        fft_reconstructed = torch.fft.fft2(input)
        fft_original = torch.fft.fft2(target)

        magnitude_reconstructed = torch.abs(fft_reconstructed)
        magnitude_original = torch.abs(fft_original)

        loss_tensor: torch.Tensor = self.loss(
            magnitude_reconstructed, magnitude_original
        )

        if flattened_images:  # then output loss should be reshaped
            loss_tensor = loss_tensor.reshape(B, H_W * self.num_modalities, C)

        return loss_tensor


    

class MaskedAutoencoder(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)
        self.norm_pix_loss = True
        self.num_channels = 5  # Set the number of channels to 5
        self.fourier_loss_fn = FourierLoss(use_l1_loss=True)  # Initialize FourierLoss

    def patchify(self, imgs):
        """
        imgs: (N, 5, H, W)
        x: (N, L, patch_size**2 * 5)
        """
        p = self.decoder_patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], self.num_channels, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * self.num_channels))
        return x

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 * 5)
        imgs: (N, 5, H, W)
        """
        p = self.decoder_patch_size
        h = w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]
        
        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.num_channels))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], self.num_channels, h * p, h * p))
        return imgs
    
    def masking_id(self, batch_size, mask_ratio):
        N, L = batch_size, self.patch_embed.num_patches
        len_keep = int(L * (1 - mask_ratio))
        
        noise = torch.rand(N, L, device=self.pos_embed.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=self.pos_embed.device)
        mask[:, :ids_keep.size(1)] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return ids_keep, ids_restore, mask

    def random_masking(self, x, ids_keep):
        N, L, D = x.shape
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        return x_masked

    def forward_encoder(self, x, mask_ratio):
        raise NotImplementedError

    def forward_decoder(self, x, ids_restore):
        raise NotImplementedError

    def forward_loss(self, imgs, cls_pred, pred, mask):
        """
        imgs: [N, 5, H, W]
        pred: [N, L, p*p*5]
        mask: [N, L], 0 is keep, 1 is remove, 
        """
        num_preds = mask.sum()
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6)**.5

        # Pixel-wise loss
        pixel_loss = (pred - target) ** 2
        pixel_loss = pixel_loss.mean(dim=-1)
        pixel_loss = (pixel_loss * mask).sum() / num_preds

        # Fourier loss
        fourier_loss = self.fourier_loss_fn(pred, target)
        fourier_loss = fourier_loss.mean(dim=-1)
        fourier_loss = (fourier_loss * mask).sum() / num_preds

        # Total loss
        total_loss = (1-0.01)*pixel_loss + 0.01*fourier_loss
        return total_loss
    
    def forward(self, imgs, mask_ratio=0.75):
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        cls_pred, pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, cls_pred, pred, mask)
        return loss, pred, mask
