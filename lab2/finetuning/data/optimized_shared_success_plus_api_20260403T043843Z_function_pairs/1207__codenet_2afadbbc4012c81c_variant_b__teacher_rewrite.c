/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1207
 * Dataset record id: teacher::codenet_2afadbbc4012c81c_variant_b::grounded_direct_v1
 * sample_id: codenet_2afadbbc4012c81c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void permuted_neighborhood_average(const float *input, int rows, int cols,
                                   const int *swap_left, const int *swap_right, int swap_count,
                                   int radius, int *perm, float *output) {
    if (!input || !swap_left || !swap_right || !perm || !output || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < cols; ++i) {
        perm[i] = i;
    }

    for (int i = 0; i < swap_count; ++i) {
        int x = swap_left[i];
        int y = swap_right[i];
        if ((unsigned)x < (unsigned)cols && (unsigned)y < (unsigned)cols) {
            int tmp = perm[x];
            perm[x] = perm[y];
            perm[y] = tmp;
        }
    }

    if (radius < 0) {
        radius = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int cnt = 0;
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            for (int rr = r0; rr <= r1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const float *row_ptr = input + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[perm[cc]];
                    ++cnt;
                }
            }

            output[r * cols + c] = cnt > 0 ? (sum / (float)cnt) : 0.0f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void permuted_neighborhood_average(const float *input, int rows, int cols, const int *swap_left, const int *swap_right, int swap_count, int radius, int *perm, float *output)
{
    if (!input || !swap_left || !swap_right || !perm || !output || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < cols; ++i) {
        perm[i] = i;
    }

    for (int i = 0; i < swap_count; ++i) {
        int x = swap_left[i];
        int y = swap_right[i];
        if ((unsigned)x < (unsigned)cols && (unsigned)y < (unsigned)cols) {
            int tmp = perm[x];
            perm[x] = perm[y];
            perm[y] = tmp;
        }
    }

    if (radius < 0) {
        radius = 0;
    }

    float perm_row[cols];
    float row_sum[cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            row_sum[c] = 0.0f;
        }

        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }
        int vcount = r1 - r0 + 1;

        for (int rr = r0; rr <= r1; ++rr) {
            const float *row_ptr = input + rr * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vperm = __riscv_vle32_v_i32m1((const int32_t *)(perm + c), vl);
                vuint32m1_t voff =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vperm),
                                          (uint32_t)sizeof(float), vl);
                vfloat32m1_t vvals = __riscv_vluxei32_v_f32m1(row_ptr, voff, vl);
                __riscv_vse32_v_f32m1(perm_row + c, vvals, vl);
                c += (int)vl;
            }

            for (int dc = -radius; dc <= radius; ++dc) {
                int shift = dc >= 0 ? dc : -dc;
                int len = cols - shift;
                if (len <= 0) {
                    continue;
                }

                float *dst = dc >= 0 ? row_sum : (row_sum + shift);
                const float *src = dc >= 0 ? (perm_row + shift) : perm_row;

                int idx = 0;
                while (idx < len) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(len - idx));
                    vfloat32m1_t vdst = __riscv_vle32_v_f32m1(dst + idx, vl);
                    vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + idx, vl);
                    vdst = __riscv_vfadd_vv_f32m1(vdst, vsrc, vl);
                    __riscv_vse32_v_f32m1(dst + idx, vdst, vl);
                    idx += (int)vl;
                }
            }
        }

        float *out_row = output + r * cols;

        int interior_start = radius;
        if (interior_start > cols) {
            interior_start = cols;
        }

        int interior_end = cols - radius;
        if (interior_end < 0) {
            interior_end = 0;
        }
        if (interior_end > cols) {
            interior_end = cols;
        }
        if (interior_end < interior_start) {
            interior_end = interior_start;
        }

        for (int c = 0; c < interior_start; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }
            int hcount = c1 - c0 + 1;
            int cnt = vcount * hcount;
            out_row[c] = cnt > 0 ? (row_sum[c] / (float)cnt) : 0.0f;
        }

        if (interior_start < interior_end) {
            float inv_cnt = 1.0f / (float)(vcount * (2 * radius + 1));
            int idx = interior_start;
            while (idx < interior_end) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(interior_end - idx));
                vfloat32m1_t vsum = __riscv_vle32_v_f32m1(row_sum + idx, vl);
                vsum = __riscv_vfmul_vf_f32m1(vsum, inv_cnt, vl);
                __riscv_vse32_v_f32m1(out_row + idx, vsum, vl);
                idx += (int)vl;
            }
        }

        for (int c = interior_end; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }
            int hcount = c1 - c0 + 1;
            int cnt = vcount * hcount;
            out_row[c] = cnt > 0 ? (row_sum[c] / (float)cnt) : 0.0f;
        }
    }
}
