/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0556
 * Dataset record id: teacher::codenet_12c78ed4547767b3_variant_b::grounded_direct_v1
 * sample_id: codenet_12c78ed4547767b3_variant_b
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
void build_prime_prefix_matrix(const int *src, int rows, int cols, int *prefix) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = src[r * cols + c];
            if (v < 0) {
                v = -v;
            }

            int is_prime = 0;
            if (v == 2) {
                is_prime = 1;
            } else if (v > 2 && (v % 2 != 0)) {
                is_prime = 1;
                for (int d = 3; d <= v / d; d += 2) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int up = (r > 0) ? prefix[(r - 1) * cols + c] : 0;
            int left = (c > 0) ? prefix[r * cols + (c - 1)] : 0;
            int diag = (r > 0 && c > 0) ? prefix[(r - 1) * cols + (c - 1)] : 0;
            prefix[r * cols + c] = up + left - diag + is_prime;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_prefix_matrix(const int *src, int rows, int cols, int *prefix)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int running = 0;
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + row_base + c, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vsrc, vl);
            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vsrc, vneg, vl);

            vbool32_t meq2 = __riscv_vmseq_vx_i32m1_b32(vabs, 2, vl);
            vbool32_t mgt2 = __riscv_vmsgt_vx_i32m1_b32(vabs, 2, vl);
            vint32m1_t vand1 = __riscv_vand_vx_i32m1(vabs, 1, vl);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);

            vbool32_t mprime = __riscv_vmand_mm_b32(mgt2, modd, vl);
            for (int d = 3;; d += 2) {
                int d2 = d * d;
                vbool32_t mneed = __riscv_vmsge_vx_i32m1_b32(vabs, d2, vl);
                vbool32_t mactive = __riscv_vmand_mm_b32(mprime, mneed, vl);
                if (__riscv_vcpop_m_b32(mactive, vl) == 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs, d, vl);
                vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                mdiv = __riscv_vmand_mm_b32(mdiv, mactive, vl);

                vbool32_t mnotdiv = __riscv_vmnot_m_b32(mdiv, vl);
                mprime = __riscv_vmand_mm_b32(mprime, mnotdiv, vl);
            }

            vbool32_t mis_prime = __riscv_vmor_mm_b32(meq2, mprime, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vis_prime = __riscv_vadd_vx_i32m1_m(mis_prime, vzero, 1, vl);

            vint32m1_t vscan = vis_prime;
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, offset, vl);
                vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
            }
            vscan = __riscv_vadd_vx_i32m1(vscan, running, vl);

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vscan, vl - 1, vl);
            running = __riscv_vmv_x_s_i32m1_i32(vlast);

            if (r > 0) {
                vint32m1_t vup = __riscv_vle32_v_i32m1(prefix + (r - 1) * cols + c, vl);
                vscan = __riscv_vadd_vv_i32m1(vscan, vup, vl);
            }

            __riscv_vse32_v_i32m1(prefix + row_base + c, vscan, vl);
            c += (int)vl;
        }
    }
}
