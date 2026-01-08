import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt


def complex_gabor_filter_bank(angles=[0, 30, 60, 90, 120, 150], sigma=4.0, Lambda=8.0, gamma=1.0, size=21):
    """
    Generate complex Gabor filter bank with real and imaginary parts for multiple orientations
    according to the methodology in Section 3.1
    """
    real_filters = []
    imag_filters = []

    for theta_deg in angles:
        theta = np.deg2rad(theta_deg)

        # Real part Gabor filter (even symmetric)
        kernel_real = cv2.getGaborKernel((size, size), sigma, theta, Lambda, gamma, 0, ktype=cv2.CV_32F)

        # Imaginary part Gabor filter (odd symmetric, 90° phase shift)
        kernel_imag = cv2.getGaborKernel((size, size), sigma, theta, Lambda, gamma, np.pi / 2, ktype=cv2.CV_32F)

        # Normalize filters to have zero mean and unit energy
        kernel_real = (kernel_real - np.mean(kernel_real)) / np.std(kernel_real)
        kernel_imag = (kernel_imag - np.mean(kernel_imag)) / np.std(kernel_imag)

        real_filters.append(kernel_real)
        imag_filters.append(kernel_imag)

    # Convert to torch tensors with shape [6, 1, size, size]
    real_filters = torch.tensor(np.array(real_filters), dtype=torch.float32).unsqueeze(1)
    imag_filters = torch.tensor(np.array(imag_filters), dtype=torch.float32).unsqueeze(1)

    return real_filters, imag_filters


class DifferentiablePhaseConsistency(torch.nn.Module):
    """
    Phase-Aware Edge Prior with Differentiable Phase Consistency
    Implements Section 3.1 of the methodology
    """

    def __init__(self, angles=[0, 30, 60, 90, 120, 150]):
        super().__init__()
        self.angles = angles
        self.num_orientations = len(angles)

        # Generate complex Gabor filter bank
        real_filters, imag_filters = complex_gabor_filter_bank(angles)

        # Register as buffers to ensure they move to GPU with the model
        self.register_buffer('gabor_real', real_filters)
        self.register_buffer('gabor_imag', imag_filters)

    def forward(self, x):
        """
        Compute Phase Consistency map according to the methodology

        Args:
            x: Input tensor of shape [batch, 1, H, W]

        Returns:
            pc_map: Phase consistency map of shape [batch, H, W]
        """
        batch_size, _, H, W = x.shape

        # Apply Gabor filters to get complex responses
        # real: [batch, 6, H, W], imag: [batch, 6, H, W]
        real = F.conv2d(x, self.gabor_real, padding='same')
        imag = F.conv2d(x, self.gabor_imag, padding='same')

        # Compute local phase at each orientation: φ_j = tan^{-1}(I_j / R_j)
        # phi: [batch, 6, H, W]
        phi = torch.atan2(imag, real)

        # Compute mean phase across orientations: (1/6) * Σ φ_k
        # phi_mean: [batch, 1, H, W]
        phi_mean = torch.mean(phi, dim=1, keepdim=True)

        # Compute phase deviation: Δφ_j = φ_j - phi_mean
        # delta_phi: [batch, 6, H, W]
        delta_phi = phi - phi_mean

        # Compute phase consistency: PC = 1 - (1/(2π)) * |Σ cos(Δφ_j)|
        # Following Kovesi's formulation
        pc_map = 1 - (1 / (2 * np.pi)) * torch.abs(torch.sum(torch.cos(delta_phi), dim=1))

        return pc_map


class PhaseConsistencyGuidedEnhancement:
    """
    Causal Enhancement via Phase-Consistency-Guided Weighting
    Implements Section 3.2 of the methodology
    """

    def __init__(self, alpha=1.5):
        self.alpha = alpha
        self.pc_module = DifferentiablePhaseConsistency()

    def preprocess_image(self, image):
        """
        Preprocess input image to standardized format
        """
        if isinstance(image, torch.Tensor):
            if image.dim() == 2:
                image = image.unsqueeze(0).unsqueeze(0)
            elif image.dim() == 3:
                if image.shape[0] == 1 or image.shape[1] == 1:
                    image = image.unsqueeze(0) if image.shape[0] != 1 else image
                else:
                    raise ValueError("Expected single-channel image.")
            elif image.dim() != 4:
                raise ValueError(f"Unsupported tensor dimensions: {image.dim()}")

            image = image.to(torch.float32)
            if image.max() > 1.0:
                image = image / 255.0

            return image

        elif isinstance(image, np.ndarray):
            # Convert to grayscale if needed
            if image.ndim == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim != 2:
                raise ValueError("Input image must be 2D grayscale.")

            # Normalize to [0, 1]
            if image.dtype != np.float32:
                image = image.astype(np.float32)
            if image.max() > 1.0:
                image = image / 255.0

            # Convert to tensor
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            return image

        else:
            raise TypeError(f"Unsupported input type: {type(image)}")

    def compute_enhancement_weights(self, pc_map):
        """
        Transform PC values to spatial enhancement weights using sigmoid
        w(x,y) = σ(10 * PC(x,y) - 5)
        """
        return torch.sigmoid(10 * pc_map - 5)

    def apply_enhancement(self, image, weights):
        """
        Apply multiplicative contrast modulation
        I_enhanced(x,y) = I(x,y) * (1 + α * w(x,y))
        """
        # Ensure image and weights have compatible shapes
        if image.shape[2:] != weights.shape[1:]:
            weights = weights.unsqueeze(1)  # Add channel dimension if needed

        enhanced = image * (1 + self.alpha * weights)
        enhanced = torch.clamp(enhanced, 0, 1)
        return enhanced

    def enhance(self, image, return_intermediates=False, debug=False):
        """
        Complete causal enhancement pipeline

        Args:
            image: Input image (numpy array or torch tensor)
            return_intermediates: If True, return intermediate results
            debug: If True, print debug information

        Returns:
            Enhanced image and optionally intermediate results
        """
        # Preprocess input
        image_tensor = self.preprocess_image(image)

        if debug:
            print(f"📊 Input stats:")
            print(f"   Shape: {image_tensor.shape}")
            print(f"   Range: [{image_tensor.min().item():.3f}, {image_tensor.max().item():.3f}]")

        # Compute Phase Consistency map (Section 3.1)
        pc_map = self.pc_module(image_tensor)

        if debug:
            print(f"📊 PC Map stats:")
            print(f"   Min: {pc_map.min().item():.4f}, Max: {pc_map.max().item():.4f}")
            print(f"   Mean: {pc_map.mean().item():.4f}, Std: {pc_map.std().item():.4f}")

        # Compute enhancement weights (Section 3.2)
        weights = self.compute_enhancement_weights(pc_map)

        if debug:
            print(f"📊 Weight Map stats:")
            print(f"   Min: {weights.min().item():.4f}, Max: {weights.max().item():.4f}")
            print(f"   Mean: {weights.mean().item():.4f}, Std: {weights.std().item():.4f}")

        # Apply enhancement
        enhanced_tensor = self.apply_enhancement(image_tensor, weights)

        # Convert back to numpy
        enhanced_np = enhanced_tensor.squeeze().cpu().numpy()

        if return_intermediates:
            intermediates = {
                'pc_map': pc_map.squeeze().cpu().numpy(),
                'weights': weights.squeeze().cpu().numpy(),
                'original': image_tensor.squeeze().cpu().numpy()
            }
            return enhanced_np, intermediates
        else:
            return enhanced_np


def visualize_results(original, enhanced, intermediates, save_path=None):
    """
    Visualize original, enhanced, and intermediate results
    """
    pc_map = intermediates['pc_map']
    weights = intermediates['weights']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Original image
    axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    # Phase Consistency map
    im1 = axes[0, 1].imshow(pc_map, cmap='viridis')
    axes[0, 1].set_title('Phase Consistency Map')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1])

    # Enhancement weights
    im2 = axes[0, 2].imshow(weights, cmap='hot')
    axes[0, 2].set_title('Enhancement Weights')
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2])

    # Enhanced image
    axes[1, 0].imshow(enhanced, cmap='gray')
    axes[1, 0].set_title('Enhanced Image')
    axes[1, 0].axis('off')

    # Difference
    diff = enhanced - original
    im3 = axes[1, 1].imshow(diff, cmap='coolwarm', vmin=-0.5, vmax=0.5)
    axes[1, 1].set_title('Difference (Enhanced - Original)')
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1])

    # Side-by-side comparison - 修复这里的问题
    # 确保原始图像和增强图像都是相同的数值范围
    if original.max() > 1.0:
        original_display = original / 255.0
    else:
        original_display = original

    if enhanced.max() > 1.0:
        enhanced_display = enhanced / 255.0
    else:
        enhanced_display = enhanced

    # 创建对比图
    comparison = np.hstack([original_display, enhanced_display])
    axes[1, 2].imshow(comparison, cmap='gray')
    axes[1, 2].set_title('Left: Original, Right: Enhanced')
    axes[1, 2].axis('off')

    # 在对比图上添加分割线
    height, width = original_display.shape
    axes[1, 2].axvline(x=width, color='red', linestyle='--', linewidth=2)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Visualization saved to: {save_path}")

    plt.show()


def save_image(image, save_path, normalize=True):
    """
    Save image to file
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()

    if normalize and image.max() <= 1.0:
        image_uint8 = (image * 255).astype(np.uint8)
    else:
        image_uint8 = image.astype(np.uint8)

    cv2.imwrite(save_path, image_uint8)
    print(f"✅ Image saved to: {save_path}")


# ========================
# Example Usage
# ========================
if __name__ == "__main__":
    # Configuration
    input_image_path = r"C:\Users\10037\Desktop\1111\00\crop_16.jpg"
    output_folder = r"C:\Users\10037\Desktop\Robust_PGCE_Results"

    os.makedirs(output_folder, exist_ok=True)

    # Load image
    original_image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
    if original_image is None:
        # If image not found, create a sample image for testing
        print("⚠️  Input image not found, creating a sample image for testing")
        original_image = np.random.rand(256, 256) * 255
        original_image = original_image.astype(np.uint8)
        # Add some synthetic edges for testing
        original_image[100:150, 50:200] = 200
        original_image[50:100, 100:150] = 50

    print(f"🖼️ Original image: {original_image.shape}, dtype: {original_image.dtype}")

    # Initialize enhancement module
    enhancer = PhaseConsistencyGuidedEnhancement(alpha=1.5)

    # Perform enhancement with intermediate results
    enhanced_image, intermediates = enhancer.enhance(
        original_image,
        return_intermediates=True,
        debug=True
    )

    # Save results
    save_image(original_image, os.path.join(output_folder, "original.png"))
    save_image(enhanced_image, os.path.join(output_folder, "enhanced.png"))
    save_image(intermediates['pc_map'], os.path.join(output_folder, "pc_map.png"))
    save_image(intermediates['weights'], os.path.join(output_folder, "weights.png"))

    # Create comparison image - 修复这里的问题
    # 确保两个图像都是相同的数值范围
    if original_image.max() > 1.0:
        original_display = original_image
    else:
        original_display = (original_image * 255).astype(np.uint8)

    if enhanced_image.max() > 1.0:
        enhanced_display = (enhanced_image).astype(np.uint8)
    else:
        enhanced_display = (enhanced_image * 255).astype(np.uint8)

    comparison = np.hstack([original_display, enhanced_display])
    save_image(comparison, os.path.join(output_folder, "comparison.png"), normalize=False)

    # Visualize results
    visualize_results(
        original_image,
        enhanced_image,
        intermediates,
        save_path=os.path.join(output_folder, "detailed_analysis.png")
    )

    print("🎉 Enhancement completed successfully!")
    print(f"📁 Results saved to: {output_folder}")

    # Print some quantitative metrics
    pc_map = intermediates['pc_map']
    print(f"\n📈 Quantitative Analysis:")
    print(f"   PC Map - Defect regions: ~{pc_map.max():.2f}")
    print(f"   PC Map - Background: ~{pc_map.min():.2f}")
    print(f"   Contrast improvement: {enhanced_image.std() / original_image.std():.2f}x")