/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4779
 * Dataset record id: teacher::codenet_b9bd1710da7f3fda_variant_b::grounded_direct_v1
 * sample_id: codenet_b9bd1710da7f3fda_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void reorder_parity_and_cross_sum(const int *src, int rows, int cols, int *reordered, int *cross_sum)
{
    if (!src || !reordered || !cross_sum || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int even_pos = 0;
        int odd_pos = cols - 1;
        int base = r * cols;

        for (int c = 0; c < cols; ++c) {
            int v = src[base + c];
            if ((v & 1) == 0) {
                reordered[base + even_pos] = v;
                ++even_pos;
            } else {
                reordered[base + odd_pos] = v;
                --odd_pos;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            int acc = reordered[idx];

            if (r > 0) {
                acc += reordered[idx - cols];
            }
            if (r + 1 < rows) {
                acc += reordered[idx + cols];
            }
            if (c > 0) {
                acc += reordered[idx - 1];
            }
            if (c + 1 < cols) {
                acc += reordered[idx + 1];
            }

            cross_sum[idx] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_parity_and_cross_sum(const int *src, int rows, int cols, int *reordered, int *cross_sum)
{
    if (!src || !reordered || !cross_sum || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int even_pos = 0;
        int odd_pos = cols - 1;
        int base = r * cols;
        const int *row = src + base;
        int *out = reordered + base;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);

            vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
            vbool32_t even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);

            size_t even_cnt = __riscv_vcpop_m_b32(even, vl);
            size_t odd_cnt = vl - even_cnt;

            if (even_cnt) {
                vint32m1_t ve = __riscv_vcompress_vm_i32m1(v, even, vl);
                size_t vl_e = __riscv_vsetvl_e32m1(even_cnt);
                __riscv_vse32_v_i32m1((int32_t *)(out + even_pos), ve, vl_e);
                even_pos += (int)even_cnt;
            }
            if (odd_cnt) {
                vbool32_t odd = __riscv_vmnot_m_b32(even, vl);
                vint32m1_t vo = __riscv_vcompress_vm_i32m1(v, odd, vl);
                size_t vl_o = __riscv_vsetvl_e32m1(odd_cnt);
                __riscv_vsse32_v_i32m1((int32_t *)(out + odd_pos), -(ptrdiff_t)sizeof(int), vo, vl_o);
                odd_pos -= (int)odd_cnt;
            }

            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        const int *curr = reordered + base;
        int *dst = cross_sum + base;
        const int *up = (r > 0) ? (curr - cols) : 0;
        const int *down = (r + 1 < rows) ? (curr + cols) : 0;

        if (cols == 1) {
            int acc = curr[0];
            if (up) {
                acc += up[0];
            }
            if (down) {
                acc += down[0];
            }
            dst[0] = acc;
            continue;
        }

        {
            int acc0 = curr[0];
            if (up) {
                acc0 += up[0];
            }
            if (down) {
                acc0 += down[0];
            }
            acc0 += curr[1];
            dst[0] = acc0;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(curr + c), vl);

            if (up) {
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vup, vl);
            }
            if (down) {
                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vdown, vl);
            }

            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(curr + c - 1), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(curr + c + 1), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

            __riscv_vse32_v_i32m1((int32_t *)(dst + c), vacc, vl);
            c += (int)vl;
        }

        {
            int last = cols - 1;
            int accl = curr[last];
            if (up) {
                accl += up[last];
            }
            if (down) {
                accl += down[last];
            }
            accl += curr[last - 1];
            dst[last] = accl;
        }
    }
}
