/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4157
 * Dataset record id: teacher::codenet_9fdb9942b3c7c39d_variant_b::grounded_direct_v1
 * sample_id: codenet_9fdb9942b3c7c39d_variant_b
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
long long fenwick2d_rect_sum(const long long *bit, int rows, int cols, int top, int left, int bottom, int right) {
    if (bit == 0 || rows <= 0 || cols <= 0) return 0;
    if (top > bottom || left > right) return 0;
    if (bottom < 0 || right < 0 || top >= rows || left >= cols) return 0;

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (right >= cols) right = cols - 1;

    long long sum_br = 0, sum_tr = 0, sum_bl = 0, sum_tl = 0;
    int i, j;

    for (i = bottom; i >= 0; i = (i & (i + 1)) - 1) {
        const long long *row = bit + i * cols;
        for (j = right; j >= 0; j = (j & (j + 1)) - 1) {
            sum_br += row[j];
        }
    }

    if (top > 0) {
        int up = top - 1;
        for (i = up; i >= 0; i = (i & (i + 1)) - 1) {
            const long long *row = bit + i * cols;
            for (j = right; j >= 0; j = (j & (j + 1)) - 1) {
                sum_tr += row[j];
            }
        }
    }

    if (left > 0) {
        int lp = left - 1;
        for (i = bottom; i >= 0; i = (i & (i + 1)) - 1) {
            const long long *row = bit + i * cols;
            for (j = lp; j >= 0; j = (j & (j + 1)) - 1) {
                sum_bl += row[j];
            }
        }
    }

    if (top > 0 && left > 0) {
        int up = top - 1;
        int lp = left - 1;
        for (i = up; i >= 0; i = (i & (i + 1)) - 1) {
            const long long *row = bit + i * cols;
            for (j = lp; j >= 0; j = (j & (j + 1)) - 1) {
                sum_tl += row[j];
            }
        }
    }

    return sum_br - sum_tr - sum_bl + sum_tl;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fenwick2d_rect_sum(const long long *bit, int rows, int cols, int top, int left, int bottom, int right)
{
    if (bit == 0 || rows <= 0 || cols <= 0) return 0;
    if (top > bottom || left > right) return 0;
    if (bottom < 0 || right < 0 || top >= rows || left >= cols) return 0;

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom >= rows) bottom = rows - 1;
    if (right >= cols) right = cols - 1;

    const int region_r[4] = {bottom, top - 1, bottom, top - 1};
    const int region_c[4] = {right, right, left - 1, left - 1};
    const int region_sign[4] = {1, -1, -1, 1};

    const size_t vl = __riscv_vsetvlmax_e64m1();
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
    const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);

    long long total = 0;
    for (int rg = 0; rg < 4; ++rg) {
        int rlim = region_r[rg];
        int clim = region_c[rg];
        if (rlim < 0 || clim < 0) continue;

        uint64_t offs[256];
        int jcount = 0;
        for (int j = clim; j >= 0; j = (j & (j + 1)) - 1) {
            offs[jcount++] = (uint64_t)(unsigned)j << 3;
        }

        const int vli = (int)vl;
        int padded = ((jcount + vli - 1) / vli) * vli;
        for (int k = jcount; k < padded; ++k) {
            offs[k] = 0;
        }

        vint64m1_t vsum = vzero;
        for (int i = rlim; i >= 0; i = (i & (i + 1)) - 1) {
            const int64_t *row = (const int64_t *)(bit + (long long)i * (long long)cols);
            for (int k = 0; k < padded; k += vli) {
                vuint64m1_t voff = __riscv_vle64_v_u64m1(offs + k, vl);
                vint64m1_t v = __riscv_vloxei64_v_i64m1(row, voff, vl);

                vuint64m1_t vid_base = __riscv_vadd_vx_u64m1(vid, (uint64_t)(unsigned)k, vl);
                vbool64_t m_active = __riscv_vmsltu_vx_u64m1_b64(vid_base, (uint64_t)(unsigned)jcount, vl);
                v = __riscv_vmerge_vvm_i64m1(vzero, v, m_active, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
            }
        }

        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero1, vl);
        long long region_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        total += (long long)region_sign[rg] * region_sum;
    }

    return total;
}
