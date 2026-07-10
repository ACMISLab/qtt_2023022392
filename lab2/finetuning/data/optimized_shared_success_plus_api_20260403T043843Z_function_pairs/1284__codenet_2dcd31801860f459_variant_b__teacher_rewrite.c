/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1284
 * Dataset record id: teacher::codenet_2dcd31801860f459_variant_b::grounded_direct_v1
 * sample_id: codenet_2dcd31801860f459_variant_b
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
int compute_block_hist_l1(const unsigned char *a,
                          const unsigned char *b,
                          int rows,
                          int cols,
                          int block_h,
                          int block_w,
                          int *out_l1) {
    if (!a || !b || !out_l1 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_idx = 0;

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            int cnt[256];
            for (int k = 0; k < 256; ++k) {
                cnt[k] = 0;
            }

            for (int r = 0; r < block_h; ++r) {
                int base = (br + r) * cols + bc;
                for (int c = 0; c < block_w; ++c) {
                    unsigned char va = a[base + c];
                    unsigned char vb = b[base + c];
                    cnt[va] += 1;
                    cnt[vb] -= 1;
                }
            }

            int l1 = 0;
            for (int k = 0; k < 256; ++k) {
                int v = cnt[k];
                l1 += (v < 0) ? -v : v;
            }

            out_l1[out_idx++] = l1;
        }
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_hist_l1(const unsigned char *a, const unsigned char *b, int rows, int cols, int block_h, int block_w, int *out_l1)
{
    if (!a || !b || !out_l1 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_idx = 0;

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            int cnt[256];
            int z = 0;
            while (z < 256) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(256 - z));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(&cnt[z], vzero, vl);
                z += (int)vl;
            }

            for (int r = 0; r < block_h; ++r) {
                int base = (br + r) * cols + bc;
                const unsigned char *pa = a + base;
                const unsigned char *pb = b + base;
                for (int c = 0; c < block_w; ++c) {
                    unsigned char va = pa[c];
                    unsigned char vb = pb[c];
                    cnt[va] += 1;
                    cnt[vb] -= 1;
                }
            }

            size_t vlmax = __riscv_vsetvl_e32m1(256);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            int k = 0;
            while (k < 256) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - k));
                vint32m1_t vcnt = __riscv_vle32_v_i32m1(&cnt[k], vl);
                vint32m1_t sign = __riscv_vsra_vx_i32m1(vcnt, 31, vl);
                vint32m1_t x_xor = __riscv_vxor_vv_i32m1(vcnt, sign, vl);
                vint32m1_t vabs = __riscv_vsub_vv_i32m1(x_xor, sign, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
                k += (int)vl;
            }
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t l1 = 0;
            __riscv_vse32_v_i32m1(&l1, vred, 1);

            out_l1[out_idx++] = l1;
        }
    }

    return out_idx;
}
