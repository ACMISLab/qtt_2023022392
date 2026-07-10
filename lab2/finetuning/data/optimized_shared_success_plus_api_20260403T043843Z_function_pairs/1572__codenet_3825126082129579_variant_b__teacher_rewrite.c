/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1572
 * Dataset record id: teacher::codenet_3825126082129579_variant_b::grounded_direct_v1
 * sample_id: codenet_3825126082129579_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int box_blur_tiled_i32(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    int r = 0;
    while (r < rows) {
        int left = r * cols;
        int right = left + (cols - 1);
        dst[left] = src[left];
        dst[right] = src[right];
        r++;
    }

    int c = 0;
    while (c < cols) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
        c++;
    }

    long long checksum = 0;
    int block_r = 1;
    while (block_r < rows - 1) {
        int block_r_end = block_r + tile_h;
        if (block_r_end > rows - 1) {
            block_r_end = rows - 1;
        }

        int block_c = 1;
        while (block_c < cols - 1) {
            int block_c_end = block_c + tile_w;
            if (block_c_end > cols - 1) {
                block_c_end = cols - 1;
            }

            int i = block_r;
            while (i < block_r_end) {
                int up = (i - 1) * cols;
                int mid = i * cols;
                int down = (i + 1) * cols;
                int j = block_c;

                while (j < block_c_end) {
                    int sum =
                        src[up + j - 1] + src[up + j] + src[up + j + 1] +
                        src[mid + j - 1] + src[mid + j] + src[mid + j + 1] +
                        src[down + j - 1] + src[down + j] + src[down + j + 1];
                    int value = sum / 9;
                    dst[mid + j] = value;
                    checksum += (long long)value;
                    j++;
                }
                i++;
            }

            block_c = block_c_end;
        }

        block_r = block_r_end;
    }

    return (int)(checksum & 0x7fffffff);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int box_blur_tiled_i32(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (tile_h <= 0) {
        tile_h = 8;
    }
    if (tile_w <= 0) {
        tile_w = 8;
    }

    int r = 0;
    while (r < rows) {
        int left = r * cols;
        int right = left + (cols - 1);
        dst[left] = src[left];
        dst[right] = src[right];
        r++;
    }

    int c = 0;
    while (c < cols) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
        c++;
    }

    long long checksum = 0;

    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vchecksum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int block_r = 1;
    while (block_r < rows - 1) {
        int block_r_end = block_r + tile_h;
        if (block_r_end > rows - 1) {
            block_r_end = rows - 1;
        }

        int block_c = 1;
        while (block_c < cols - 1) {
            int block_c_end = block_c + tile_w;
            if (block_c_end > cols - 1) {
                block_c_end = cols - 1;
            }

            int i = block_r;
            while (i < block_r_end) {
                int up = (i - 1) * cols;
                int mid = i * cols;
                int down = (i + 1) * cols;

                int j = block_c;
                while (j + (int)vlmax <= block_c_end) {
                    const int32_t *upm1 = src32 + up + (j - 1);
                    const int32_t *up0 = upm1 + 1;
                    const int32_t *upp1 = upm1 + 2;

                    const int32_t *midm1 = src32 + mid + (j - 1);
                    const int32_t *mid0 = midm1 + 1;
                    const int32_t *midp1 = midm1 + 2;

                    const int32_t *downm1 = src32 + down + (j - 1);
                    const int32_t *down0 = downm1 + 1;
                    const int32_t *downp1 = downm1 + 2;

                    vint32m1_t vs = __riscv_vle32_v_i32m1(upm1, vlmax);
                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(up0, vlmax), vlmax);
                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(upp1, vlmax), vlmax);

                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(midm1, vlmax), vlmax);
                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(mid0, vlmax), vlmax);
                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(midp1, vlmax), vlmax);

                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(downm1, vlmax), vlmax);
                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(down0, vlmax), vlmax);
                    vs = __riscv_vadd_vv_i32m1(vs, __riscv_vle32_v_i32m1(downp1, vlmax), vlmax);

                    vint32m1_t vout = __riscv_vdiv_vx_i32m1(vs, 9, vlmax);
                    __riscv_vse32_v_i32m1(dst32 + mid + j, vout, vlmax);
                    vchecksum = __riscv_vadd_vv_i32m1(vchecksum, vout, vlmax);
                    j += (int)vlmax;
                }
                while (j < block_c_end) {
                    int sum =
                        src[up + j - 1] + src[up + j] + src[up + j + 1] +
                        src[mid + j - 1] + src[mid + j] + src[mid + j + 1] +
                        src[down + j - 1] + src[down + j] + src[down + j + 1];
                    int value = sum / 9;
                    dst[mid + j] = value;
                    checksum += (long long)value;
                    j++;
                }
                i++;
            }

            block_c = block_c_end;
        }

        block_r = block_r_end;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vchecksum, vzero, vlmax);
    int32_t checksum_buf[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(checksum_buf, vreduced, vl1);
    checksum += (long long)checksum_buf[0];

    return (int)(checksum & 0x7fffffff);
}
