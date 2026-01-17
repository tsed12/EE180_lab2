#include "opencv2/imgproc/imgproc.hpp"
#include "sobel_alg.h"
#include <arm_neon.h>
using namespace cv;

/*******************************************
 * Model: grayScale
 * Input: Mat img
 * Output: None directly. Modifies a ref parameter img_gray_out
 * Desc: This module converts the image to grayscale
 ********************************************/
/***older
void grayScale(Mat& img, Mat& img_gray_out)
{
  double color;

  // Convert to grayscale
  for (int i=0; i<img.rows; i++) {
    for (int j=0; j<img.cols; j++) {
      color = .114*img.data[STEP0*i + STEP1*j] +
              .587*img.data[STEP0*i + STEP1*j + 1] +
              .299*img.data[STEP0*i + STEP1*j + 2];
      img_gray_out.data[IMG_WIDTH*i + j] = color;
    }
  }
}

***/
void grayScale(Mat& src, Mat& dst) {
    uint8_t* rgb_ptr = src.data;
    uint8_t* gray_ptr = dst.data;
    int num_pixels = IMG_WIDTH * IMG_HEIGHT;

    for (int i = 0; i < num_pixels; i += 16) {
        // 1. Load 16 pixels and separate R, G, B
        uint8x16x3_t rgb = vld3q_u8(rgb_ptr + i * 3);

        // 2. Widen Red, Green, and Blue lanes from 8-bit to 16-bit
        uint16x8_t r_low = vmovl_u8(vget_low_u8(rgb.val[0]));
        uint16x8_t r_high = vmovl_u8(vget_high_u8(rgb.val[0]));
        
        uint16x8_t g_low = vmovl_u8(vget_low_u8(rgb.val[1]));
        uint16x8_t g_high = vmovl_u8(vget_high_u8(rgb.val[1]));
        
        uint16x8_t b_low = vmovl_u8(vget_low_u8(rgb.val[2]));
        uint16x8_t b_high = vmovl_u8(vget_high_u8(rgb.val[2]));

        // 3. Perform 16-bit math: (R*77 + G*150 + B*29)
        // Process Low 8 pixels
        uint16x8_t res_l = vmulq_n_u16(r_low, 77);
        res_l = vmlaq_n_u16(res_l, g_low, 150);
        res_l = vmlaq_n_u16(res_l, b_low, 29);

        // Process High 8 pixels
        uint16x8_t res_h = vmulq_n_u16(r_high, 77);
        res_h = vmlaq_n_u16(res_h, g_high, 150);
        res_h = vmlaq_n_u16(res_h, b_high, 29);

        // 4. Shift right by 8 (divide by 256) and narrow back to 8-bit
        uint8x8_t final_low = vshrn_n_u16(res_l, 8);
        uint8x8_t final_high = vshrn_n_u16(res_h, 8);

        // 5. Combine and Store
        vst1q_u8(gray_ptr + i, vcombine_u8(final_low, final_high));
    }
}

/*
grayScaleMT
*/
/*
void grayScale_MT(Mat& src, Mat& dst, int start, int end) {
    for (int y = start; y < end; y++) {
        uint8_t* rgb_ptr = src.ptr<uint8_t>(y);
        uint8_t* gray_ptr = dst.ptr<uint8_t>(y);

        for (int x = 0; x < IMG_WIDTH; x += 16) {
            // Load 16 RGB pixels (interleaved) and de-interleave
            uint8x16x3_t rgb = vld3q_u8(rgb_ptr + x * 3);

            // Widen to 16-bit to allow for multiplication
            uint16x8_t r_low = vmovl_u8(vget_low_u8(rgb.val[0]));
            uint16x8_t r_high = vmovl_u8(vget_high_u8(rgb.val[0]));
            uint16x8_t g_low = vmovl_u8(vget_low_u8(rgb.val[1]));
            uint16x8_t g_high = vmovl_u8(vget_high_u8(rgb.val[1]));
            uint16x8_t b_low = vmovl_u8(vget_low_u8(rgb.val[2]));
            uint16x8_t b_high = vmovl_u8(vget_high_u8(rgb.val[2]));

            // Math: (R*77 + G*150 + B*29)
            uint16x8_t res_l = vmulq_n_u16(r_low, 77);
            res_l = vmlaq_n_u16(res_l, g_low, 150);
            res_l = vmlaq_n_u16(res_l, b_low, 29);

            uint16x8_t res_h = vmulq_n_u16(r_high, 77);
            res_h = vmlaq_n_u16(res_h, g_high, 150);
            res_h = vmlaq_n_u16(res_h, b_high, 29);

            // Shift right by 8 and narrow back to 8-bit
            uint8x8_t final_low = vshrn_n_u16(res_l, 8);
            uint8x8_t final_high = vshrn_n_u16(res_h, 8);

            // Store 16 grayscale pixels
            vst1q_u8(gray_ptr + x, vcombine_u8(final_low, final_high));
        }
    }
}
*/
/*
void grayScale_MT(Mat& src, Mat& dst, int start, int end) {
    for (int y = start; y < end; y++) {
        uint8_t* rgb_ptr = src.ptr<uint8_t>(y);
        uint8_t* gray_ptr = dst.ptr<uint8_t>(y);

        for (int x = 0; x < IMG_WIDTH; x += 16) {
            uint8x16x3_t rgb = vld3q_u8(rgb_ptr + x * 3);

            // Corrected: vmull_u8 and vmlal_u8 (no _n_)
            // Process Lower 8 Pixels
            uint16x8_t res_l = vmull_u8(vget_low_u8(rgb.val[0]), vdup_n_u8(77));
            res_l = vmlal_u8(res_l, vget_low_u8(rgb.val[1]), vdup_n_u8(150));
            res_l = vmlal_u8(res_l, vget_low_u8(rgb.val[2]), vdup_n_u8(29));

            // Process Higher 8 Pixels
            uint16x8_t res_h = vmull_u8(vget_high_u8(rgb.val[0]), vdup_n_u8(77));
            res_h = vmlal_u8(res_h, vget_high_u8(rgb.val[1]), vdup_n_u8(150));
            res_h = vmlal_u8(res_h, vget_high_u8(rgb.val[2]), vdup_n_u8(29));

            uint8x8_t final_low = vshrn_n_u16(res_l, 8);
            uint8x8_t final_high = vshrn_n_u16(res_h, 8);

            vst1q_u8(gray_ptr + x, vcombine_u8(final_low, final_high));
        }
    }
}
*/
/*
void grayScale_MT(Mat& src, Mat& dst, int start, int end) {
    // Pre-load constants into registers once
    uint8x8_t r_coeff = vdup_n_u8(77);
    uint8x8_t g_coeff = vdup_n_u8(150);
    uint8x8_t b_coeff = vdup_n_u8(29);

    for (int y = start; y < end; y++) {
        uint8_t* rgb_ptr = src.ptr<uint8_t>(y);
        uint8_t* gray_ptr = dst.ptr<uint8_t>(y);

        for (int x = 0; x < IMG_WIDTH; x += 16) {
            uint8x16x3_t rgb = vld3q_u8(rgb_ptr + x * 3);

            // Process Lower 8 Pixels
            uint16x8_t res_l = vmull_u8(vget_low_u8(rgb.val[0]), r_coeff);
            res_l = vmlal_u8(res_l, vget_low_u8(rgb.val[1]), g_coeff);
            res_l = vmlal_u8(res_l, vget_low_u8(rgb.val[2]), b_coeff);

            // Process Higher 8 Pixels
            uint16x8_t res_h = vmull_u8(vget_high_u8(rgb.val[0]), r_coeff);
            res_h = vmlal_u8(res_h, vget_high_u8(rgb.val[1]), g_coeff);
            res_h = vmlal_u8(res_h, vget_high_u8(rgb.val[2]), b_coeff);

            // Narrow and Store
            vst1q_u8(gray_ptr + x, vcombine_u8(vshrn_n_u16(res_l, 8), vshrn_n_u16(res_h, 8)));
        }
    }
}
*/
void grayScale_MT(Mat& src, Mat& dst, int start, int end) {
    // Pre-load constants into registers once to save cycles
    const uint8x8_t r_coeff = vdup_n_u8(77);
    const uint8x8_t g_coeff = vdup_n_u8(150);
    const uint8x8_t b_coeff = vdup_n_u8(29);

    for (int y = start; y < end; y++) {
        const uint8_t* rgb_ptr = src.ptr<uint8_t>(y);
        uint8_t* gray_ptr = dst.ptr<uint8_t>(y);

        // PREFETCH: Load the next row into cache while we work on this one
        // This targets your "L1 misses" directly
        if (y + 1 < end) {
            __builtin_prefetch(src.ptr<uint8_t>(y + 1), 0, 3);
            __builtin_prefetch(dst.ptr<uint8_t>(y + 1), 1, 3);
        }

        for (int x = 0; x < IMG_WIDTH; x += 16) {
            // Load 16 RGB pixels (48 bytes)
            uint8x16x3_t rgb = vld3q_u8(rgb_ptr + x * 3);

            // Lower 8 pixels: Multiply-accumulate directly into 16-bit registers
            // This replaces vmovl + vmulq with a single vmull/vmlal pair
            uint16x8_t res_l = vmull_u8(vget_low_u8(rgb.val[0]), r_coeff);
            res_l = vmlal_u8(res_l, vget_low_u8(rgb.val[1]), g_coeff);
            res_l = vmlal_u8(res_l, vget_low_u8(rgb.val[2]), b_coeff);

            // Higher 8 pixels
            uint16x8_t res_h = vmull_u8(vget_high_u8(rgb.val[0]), r_coeff);
            res_h = vmlal_u8(res_h, vget_high_u8(rgb.val[1]), g_coeff);
            res_h = vmlal_u8(res_h, vget_high_u8(rgb.val[2]), b_coeff);

            // Combined Shift + Narrow + Combine + Store
            // vshrn_n_u16: Shift right 8 and narrow to 8-bit in one step
            uint8x8_t final_l = vshrn_n_u16(res_l, 8);
            uint8x8_t final_h = vshrn_n_u16(res_h, 8);
            
            vst1q_u8(gray_ptr + x, vcombine_u8(final_l, final_h));
        }
    }
}
/*******************************************
 * Model: sobelCalc
 * Input: Mat img_in
 * Output: None directly. Modifies a ref parameter img_sobel_out
 * Desc: This module performs a sobel calculation on an image. It first
 *  converts the image to grayscale, calculates the gradient in the x
 *  direction, calculates the gradient in the y direction and sum it with Gx
 *  to finish the Sobel calculation
 ********************************************/
/***
void sobelCalc(Mat& img_gray, Mat& img_sobel_out)
{
  Mat img_outx = img_gray.clone();
  Mat img_outy = img_gray.clone();

  // Apply Sobel filter to black & white image
  unsigned short sobel;

  // Calculate the x convolution
  for (int i=1; i<img_gray.rows; i++) {
    for (int j=1; j<img_gray.cols; j++) {
      sobel = abs(img_gray.data[IMG_WIDTH*(i-1) + (j-1)] -
		  img_gray.data[IMG_WIDTH*(i+1) + (j-1)] +
		  2*img_gray.data[IMG_WIDTH*(i-1) + (j)] -
		  2*img_gray.data[IMG_WIDTH*(i+1) + (j)] +
		  img_gray.data[IMG_WIDTH*(i-1) + (j+1)] -
		  img_gray.data[IMG_WIDTH*(i+1) + (j+1)]);

      sobel = (sobel > 255) ? 255 : sobel;
      img_outx.data[IMG_WIDTH*(i) + (j)] = sobel;
    }
  }

  // Calc the y convolution
  for (int i=1; i<img_gray.rows; i++) {
    for (int j=1; j<img_gray.cols; j++) {
     sobel = abs(img_gray.data[IMG_WIDTH*(i-1) + (j-1)] -
		   img_gray.data[IMG_WIDTH*(i-1) + (j+1)] +
		   2*img_gray.data[IMG_WIDTH*(i) + (j-1)] -
		   2*img_gray.data[IMG_WIDTH*(i) + (j+1)] +
		   img_gray.data[IMG_WIDTH*(i+1) + (j-1)] -
		   img_gray.data[IMG_WIDTH*(i+1) + (j+1)]);

     sobel = (sobel > 255) ? 255 : sobel;

     img_outy.data[IMG_WIDTH*(i) + j] = sobel;
    }
  }

  // Combine the two convolutions into the output image
  for (int i=1; i<img_gray.rows; i++) {
    for (int j=1; j<img_gray.cols; j++) {
      sobel = img_outx.data[IMG_WIDTH*(i) + j] +
	img_outy.data[IMG_WIDTH*(i) + j];
      sobel = (sobel > 255) ? 255 : sobel;
      img_sobel_out.data[IMG_WIDTH*(i) + j] = sobel;
    }
  }
}

***/

void sobelCalc(Mat& src, Mat& dst) {
    for (int y = 1; y < IMG_HEIGHT - 1; y++) {
        uint8_t* top = src.ptr<uint8_t>(y - 1);
        uint8_t* mid = src.ptr<uint8_t>(y);
        uint8_t* bot = src.ptr<uint8_t>(y + 1);
        uint8_t* out = dst.ptr<uint8_t>(y);

        for (int x = 1; x < IMG_WIDTH - 8; x += 8) {
            // Load 8 pixels from each column
            uint8x8_t t0 = vld1_u8(top + x - 1); 
            uint8x8_t t1 = vld1_u8(top + x);     
            uint8x8_t t2 = vld1_u8(top + x + 1); 
            uint8x8_t m0 = vld1_u8(mid + x - 1); 
            uint8x8_t m2 = vld1_u8(mid + x + 1); 
            uint8x8_t b0 = vld1_u8(bot + x - 1); 
            uint8x8_t b1 = vld1_u8(bot + x);     
            uint8x8_t b2 = vld1_u8(bot + x + 1); 

            // Gx calculation: (t2 - t0) + 2*(m2 - m0) + (b2 - b0)
            // We use vreinterpret to tell the compiler these bits are now signed
            int16x8_t gx = vreinterpretq_s16_u16(vsubl_u8(t2, t0));
            int16x8_t m_diff = vreinterpretq_s16_u16(vsubl_u8(m2, m0));
            gx = vaddq_s16(gx, vshlq_n_s16(m_diff, 1)); // 2 * m_diff
            gx = vaddq_s16(gx, vreinterpretq_s16_u16(vsubl_u8(b2, b0)));

            // Gy calculation: (t0 + 2*t1 + t2) - (b0 + 2*b1 + b2)
            int16x8_t gy = vreinterpretq_s16_u16(vaddl_u8(t0, t2));
            gy = vaddq_s16(gy, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(t1)), 1));
            gy = vsubq_s16(gy, vreinterpretq_s16_u16(vaddl_u8(b0, b2)));
            gy = vsubq_s16(gy, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(b1)), 1));

            // Magnitude: |Gx| + |Gy|
            int16x8_t abs_gx = vabsq_s16(gx);
            int16x8_t abs_gy = vabsq_s16(gy);
            uint16x8_t sum = vaddq_u16(vreinterpretq_u16_s16(abs_gx), vreinterpretq_u16_s16(abs_gy));

            // Saturated narrow: anything > 255 becomes 255, then store 8 pixels
            vst1_u8(out + x, vqmovn_u16(sum));
        }
    }
}


/*
void sobelCalc_MT(Mat& src, Mat& dst, int start, int end) {
    for (int y = start; y < end; y++) {
        uint8_t* top = src.ptr<uint8_t>(y - 1);
        uint8_t* mid = src.ptr<uint8_t>(y);
        uint8_t* bot = src.ptr<uint8_t>(y + 1);
        uint8_t* out = dst.ptr<uint8_t>(y);

        for (int x = 1; x < IMG_WIDTH - 8; x += 8) {
            // Load 8 pixels from the 3x3 neighborhood columns
            uint8x8_t t0 = vld1_u8(top + x - 1); 
            uint8x8_t t1 = vld1_u8(top + x);     
            uint8x8_t t2 = vld1_u8(top + x + 1); 
            uint8x8_t m0 = vld1_u8(mid + x - 1); 
            uint8x8_t m2 = vld1_u8(mid + x + 1); 
            uint8x8_t b0 = vld1_u8(bot + x - 1); 
            uint8x8_t b1 = vld1_u8(bot + x);     
            uint8x8_t b2 = vld1_u8(bot + x + 1); 

            // Gx = (t2 - t0) + 2*(m2 - m0) + (b2 - b0)
            int16x8_t gx = vreinterpretq_s16_u16(vsubl_u8(t2, t0));
            int16x8_t m_diff = vreinterpretq_s16_u16(vsubl_u8(m2, m0));
            gx = vaddq_s16(gx, vshlq_n_s16(m_diff, 1)); 
            gx = vaddq_s16(gx, vreinterpretq_s16_u16(vsubl_u8(b2, b0)));

            // Gy = (t0 + 2*t1 + t2) - (b0 + 2*b1 + b2)
            int16x8_t gy = vreinterpretq_s16_u16(vaddl_u8(t0, t2));
            gy = vaddq_s16(gy, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(t1)), 1));
            gy = vsubq_s16(gy, vreinterpretq_s16_u16(vaddl_u8(b0, b2)));
            gy = vsubq_s16(gy, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(b1)), 1));

            // Magnitude = |Gx| + |Gy|
            int16x8_t abs_gx = vabsq_s16(gx);
            int16x8_t abs_gy = vabsq_s16(gy);
            uint16x8_t sum = vaddq_u16(vreinterpretq_u16_s16(abs_gx), vreinterpretq_u16_s16(abs_gy));

            // Saturated Narrow and Store
            vst1_u8(out + x, vqmovn_u16(sum));
        }
    }
}*/
/*
void sobelCalc_MT(Mat& src, Mat& dst, int start, int end) {
    for (int y = start; y < end; y++) {
        uint8_t* top = src.ptr<uint8_t>(y - 1);
        uint8_t* mid = src.ptr<uint8_t>(y);
        uint8_t* bot = src.ptr<uint8_t>(y + 1);
        uint8_t* out = dst.ptr<uint8_t>(y);

        for (int x = 1; x < IMG_WIDTH - 8; x += 8) {
            uint8x8_t t0 = vld1_u8(top + x - 1); 
            uint8x8_t t2 = vld1_u8(top + x + 1); 
            uint8x8_t m0 = vld1_u8(mid + x - 1); 
            uint8x8_t m2 = vld1_u8(mid + x + 1); 
            uint8x8_t b0 = vld1_u8(bot + x - 1); 
            uint8x8_t b2 = vld1_u8(bot + x + 1); 

            // Gx = (t2 - t0) + 2*(m2 - m0) + (b2 - b0)
            int16x8_t gx = vreinterpretq_s16_u16(vsubl_u8(t2, t0));
            int16x8_t m_diff = vreinterpretq_s16_u16(vsubl_u8(m2, m0));
            gx = vaddq_s16(gx, vshlq_n_s16(m_diff, 1)); 
            gx = vaddq_s16(gx, vreinterpretq_s16_u16(vsubl_u8(b2, b0)));

            // Gy optimization: using vabsq (absolute) and vqmovn (saturated narrow)
            uint8x8_t t1 = vld1_u8(top + x);
            uint8x8_t b1 = vld1_u8(bot + x);
            
            int16x8_t gy = vreinterpretq_s16_u16(vaddl_u8(t0, t2));
            gy = vaddq_s16(gy, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(t1)), 1));
            gy = vsubq_s16(gy, vreinterpretq_s16_u16(vaddl_u8(b0, b2)));
            gy = vsubq_s16(gy, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(b1)), 1));

            // Magnitude: |Gx| + |Gy| using saturated addition
            uint16x8_t abs_gx = vreinterpretq_u16_s16(vabsq_s16(gx));
            uint16x8_t abs_gy = vreinterpretq_u16_s16(vabsq_s16(gy));
            uint8x8_t res = vqmovn_u16(vqaddq_u16(abs_gx, abs_gy));

            vst1_u8(out + x, res);
        }
    }
}
*/
/*
void sobelCalc_MT(Mat& src, Mat& dst, int start, int end) {
    for (int y = start; y < end; y++) {
        const uint8_t* __restrict t = src.ptr<uint8_t>(y - 1);
        const uint8_t* __restrict m = src.ptr<uint8_t>(y);
        const uint8_t* __restrict b = src.ptr<uint8_t>(y + 1);
        uint8_t* __restrict out = dst.ptr<uint8_t>(y);

        int x = 1;
        for (; x <= IMG_WIDTH - 16; x += 16) {
            // Load neighbors
            uint8x16_t t0 = vld1q_u8(t + x - 1);
            uint8x16_t t1 = vld1q_u8(t + x);
            uint8x16_t t2 = vld1q_u8(t + x + 1);

            uint8x16_t m0 = vld1q_u8(m + x - 1);
            uint8x16_t m2 = vld1q_u8(m + x + 1);

            uint8x16_t b0 = vld1q_u8(b + x - 1);
            uint8x16_t b1 = vld1q_u8(b + x);
            uint8x16_t b2 = vld1q_u8(b + x + 1);

            // Gx
            int16x8_t gx_l = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(t2), vget_low_u8(t0)));
            int16x8_t gx_h = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(t2), vget_high_u8(t0)));

            gx_l = vaddq_s16(gx_l, vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(m2), vget_low_u8(m0))), 1));
            gx_h = vaddq_s16(gx_h, vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(m2), vget_high_u8(m0))), 1));

            gx_l = vaddq_s16(gx_l, vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(b2), vget_low_u8(b0))));
            gx_h = vaddq_s16(gx_h, vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(b2), vget_high_u8(b0))));

            // Gy
            int16x8_t gy_l = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(t0), vget_low_u8(t2)));
            int16x8_t gy_h = vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(t0), vget_high_u8(t2)));

            gy_l = vaddq_s16(gy_l, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(t1))), 1));
            gy_h = vaddq_s16(gy_h, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(t1))), 1));

            gy_l = vsubq_s16(gy_l, vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(b0), vget_low_u8(b2))));
            gy_h = vsubq_s16(gy_h, vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(b0), vget_high_u8(b2))));

            gy_l = vsubq_s16(gy_l, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(b1))), 1));
            gy_h = vsubq_s16(gy_h, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(b1))), 1));

            uint16x8_t mag_l = vqaddq_u16(
                vreinterpretq_u16_s16(vabsq_s16(gx_l)),
                vreinterpretq_u16_s16(vabsq_s16(gy_l)));

            uint16x8_t mag_h = vqaddq_u16(
                vreinterpretq_u16_s16(vabsq_s16(gx_h)),
                vreinterpretq_u16_s16(vabsq_s16(gy_h)));

            vst1q_u8(out + x,
                vcombine_u8(vqmovn_u16(mag_l), vqmovn_u16(mag_h)));
        }
    }
}
*/
void sobelCalc_MT(Mat& src, Mat& dst, int start, int end) {
    for (int y = start; y < end; y++) {
        const uint8_t* __restrict t = src.ptr<uint8_t>(y - 1);
        const uint8_t* __restrict m = src.ptr<uint8_t>(y);
        const uint8_t* __restrict b = src.ptr<uint8_t>(y + 1);
        uint8_t* __restrict out = dst.ptr<uint8_t>(y);

        // PREFETCH: Tell the memory controller to pull the next rows into L1 cache.
        // This is the secret to fixing your 124k L1 misses.
        if (y + 2 < end) {
            __builtin_prefetch(src.ptr<uint8_t>(y + 2), 0, 3);
            __builtin_prefetch(dst.ptr<uint8_t>(y + 2), 1, 3);
        }

        int x = 1;
        for (; x <= IMG_WIDTH - 32; x += 32) {
            // Load neighbors
            uint8x16_t t0 = vld1q_u8(t + x - 1);
            uint8x16_t t1 = vld1q_u8(t + x);
            uint8x16_t t2 = vld1q_u8(t + x + 1);

            uint8x16_t m0 = vld1q_u8(m + x - 1);
            uint8x16_t m2 = vld1q_u8(m + x + 1);

            uint8x16_t b0 = vld1q_u8(b + x - 1);
            uint8x16_t b1 = vld1q_u8(b + x);
            uint8x16_t b2 = vld1q_u8(b + x + 1);

            // --- Gx Logic ---
            // Combine vsubl and vreinterpret to reduce cycles
            int16x8_t gx_l = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(t2), vget_low_u8(t0)));
            int16x8_t gx_h = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(t2), vget_high_u8(t0)));

            int16x8_t m20_l = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(m2), vget_low_u8(m0)));
            int16x8_t m20_h = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(m2), vget_high_u8(m0)));
            
            // gx = (t2-t0) + 2*(m2-m0) + (b2-b0)
            gx_l = vaddq_s16(gx_l, vshlq_n_s16(m20_l, 1));
            gx_h = vaddq_s16(gx_h, vshlq_n_s16(m20_h, 1));

            gx_l = vaddq_s16(gx_l, vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(b2), vget_low_u8(b0))));
            gx_h = vaddq_s16(gx_h, vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(b2), vget_high_u8(b0))));

            // --- Gy Logic ---
            // gy = (t0+2*t1+t2) - (b0+2*b1+b2)
            int16x8_t gy_l = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(t0), vget_low_u8(t2)));
            int16x8_t gy_h = vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(t0), vget_high_u8(t2)));

            gy_l = vaddq_s16(gy_l, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(t1))), 1));
            gy_h = vaddq_s16(gy_h, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(t1))), 1));

            gy_l = vsubq_s16(gy_l, vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(b0), vget_low_u8(b2))));
            gy_h = vsubq_s16(gy_h, vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(b0), vget_high_u8(b2))));

            gy_l = vsubq_s16(gy_l, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(b1))), 1));
            gy_h = vsubq_s16(gy_h, vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(b1))), 1));

            // --- Magnitude Logic ---
            uint16x8_t mag_l = vqaddq_u16(vreinterpretq_u16_s16(vabsq_s16(gx_l)), 
                                          vreinterpretq_u16_s16(vabsq_s16(gy_l)));
            uint16x8_t mag_h = vqaddq_u16(vreinterpretq_u16_s16(vabsq_s16(gx_h)), 
                                          vreinterpretq_u16_s16(vabsq_s16(gy_h)));

            vst1q_u8(out + x, vcombine_u8(vqmovn_u16(mag_l), vqmovn_u16(mag_h)));
        }
    }
}
