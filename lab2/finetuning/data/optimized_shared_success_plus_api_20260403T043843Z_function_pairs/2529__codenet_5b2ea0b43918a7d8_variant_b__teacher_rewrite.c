/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2529
 * Dataset record id: teacher::codenet_5b2ea0b43918a7d8_variant_b::grounded_direct_v1
 * sample_id: codenet_5b2ea0b43918a7d8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void neighbor_selective_sum(const int *src, int rows, int cols,
                            int key, int on_key, int on_other, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int raw = src[row_base + cc];
                    int mapped = (raw == key) ? on_key : on_other;
                    acc += mapped;
                }
            }
            dst[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighbor_selective_sum(const int *src, int rows, int cols, int key, int on_key, int on_other, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (cols == 1) {
        for (int r = 0; r < rows; ++r) {
            int acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    int raw = src[rr * cols];
                    acc += (raw == key) ? on_key : on_other;
                }
            }
            dst[r * cols] = acc;
        }
        return;
    }

    if (cols == 2) {
        for (int r = 0; r < rows; ++r) {
            int acc0 = 0;
            int acc1 = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr < (unsigned)rows) {
                    const int *row = src + rr * cols;
                    int m0 = (row[0] == key) ? on_key : on_other;
                    int m1 = (row[1] == key) ? on_key : on_other;
                    int s = m0 + m1;
                    acc0 += s;
                    acc1 += s;
                }
            }
            int *dst_row = dst + r * cols;
            dst_row[0] = acc0;
            dst_row[1] = acc1;
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int acc_left = 0;
        int acc_right = 0;

        int rr0 = r - 1;
        int rr1 = r;
        int rr2 = r + 1;

        if ((unsigned)rr0 < (unsigned)rows) {
            const int *row = src + rr0 * cols;
            int m0 = (row[0] == key) ? on_key : on_other;
            int m1 = (row[1] == key) ? on_key : on_other;
            acc_left += m0 + m1;
            int mn2 = (row[cols - 2] == key) ? on_key : on_other;
            int mn1 = (row[cols - 1] == key) ? on_key : on_other;
            acc_right += mn2 + mn1;
        }
        if ((unsigned)rr1 < (unsigned)rows) {
            const int *row = src + rr1 * cols;
            int m0 = (row[0] == key) ? on_key : on_other;
            int m1 = (row[1] == key) ? on_key : on_other;
            acc_left += m0 + m1;
            int mn2 = (row[cols - 2] == key) ? on_key : on_other;
            int mn1 = (row[cols - 1] == key) ? on_key : on_other;
            acc_right += mn2 + mn1;
        }
        if ((unsigned)rr2 < (unsigned)rows) {
            const int *row = src + rr2 * cols;
            int m0 = (row[0] == key) ? on_key : on_other;
            int m1 = (row[1] == key) ? on_key : on_other;
            acc_left += m0 + m1;
            int mn2 = (row[cols - 2] == key) ? on_key : on_other;
            int mn1 = (row[cols - 1] == key) ? on_key : on_other;
            acc_right += mn2 + mn1;
        }

        int *dst_row = dst + r * cols;
        dst_row[0] = acc_left;
        dst_row[cols - 1] = acc_right;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_other = __riscv_vmv_v_x_i32m1(on_other, vl);
            vint32m1_t v_key = __riscv_vmv_v_x_i32m1(on_key, vl);

            if ((unsigned)rr0 < (unsigned)rows) {
                const int *p = src + rr0 * cols + (c - 1);
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(p + 0), vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(p + 1), vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(p + 2), vl);
                vint32m1_t m0 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v0, key, vl), vl);
                vint32m1_t m1 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v1, key, vl), vl);
                vint32m1_t m2 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v2, key, vl), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(m0, m1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, m2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }
            if ((unsigned)rr1 < (unsigned)rows) {
                const int *p = src + rr1 * cols + (c - 1);
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(p + 0), vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(p + 1), vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(p + 2), vl);
                vint32m1_t m0 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v0, key, vl), vl);
                vint32m1_t m1 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v1, key, vl), vl);
                vint32m1_t m2 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v2, key, vl), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(m0, m1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, m2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }
            if ((unsigned)rr2 < (unsigned)rows) {
                const int *p = src + rr2 * cols + (c - 1);
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(p + 0), vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(p + 1), vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(p + 2), vl);
                vint32m1_t m0 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v0, key, vl), vl);
                vint32m1_t m1 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v1, key, vl), vl);
                vint32m1_t m2 = __riscv_vmerge_vvm_i32m1(v_other, v_key, __riscv_vmseq_vx_i32m1_b32(v2, key, vl), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(m0, m1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, m2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vacc, vl);
            c += (int)vl;
        }
    }
}
