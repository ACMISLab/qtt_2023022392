/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3033
 * Dataset record id: teacher::codenet_70bc03926cb6a3e6_variant_b::grounded_direct_v1
 * sample_id: codenet_70bc03926cb6a3e6_variant_b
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
void accumulate_factorial_tiles(int rows, int cols, const int *src, int *dst, int mod) {
    if (rows <= 0 || cols <= 0 || mod <= 0 || src == 0 || dst == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src + r * cols;
        int *dst_row = dst + r * cols;
        const int *top_row = (r > 0) ? (dst + (r - 1) * cols) : 0;
        int running = 1 % mod;

        for (int c = 0; c < cols; ++c) {
            int v = src_row[c] % mod;
            if (v < 0) {
                v += mod;
            }
            running = (int)((long long)running * (v + 1) % mod);

            int neighborhood = 0;
            if (top_row) {
                neighborhood += top_row[c];
            }
            if (c > 0) {
                neighborhood += dst_row[c - 1];
            }
            if (top_row && c > 0) {
                neighborhood -= top_row[c - 1];
            }

            neighborhood %= mod;
            if (neighborhood < 0) {
                neighborhood += mod;
            }

            dst_row[c] = (running + neighborhood) % mod;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_factorial_tiles(int rows, int cols, const int *src, int *dst, int mod)
{
    if (rows <= 0 || cols <= 0 || mod <= 0 || src == 0 || dst == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src + r * cols;
        int *dst_row = dst + r * cols;
        const int *top_row = (r > 0) ? (dst + (r - 1) * cols) : 0;
        long long running_prev = (long long)(1 % mod);
        long long sum_prev = 0;
        int c = 0;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            long long modll = (long long)mod;

            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
            vint32m1_t v = __riscv_vrem_vx_i32m1(vsrc, mod, vl);
            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            v = __riscv_vadd_vx_i32m1_m(neg, v, mod, vl);

            vint32m1_t factors = __riscv_vadd_vx_i32m1(v, 1, vl);
            vint64m2_t pf = __riscv_vwadd_vx_i64m2(factors, 0, vl);
            vint64m2_t ones = __riscv_vmv_v_x_i64m2(1, vl);

            for (size_t s = 1; s < vl; s <<= 1) {
                vint64m2_t shifted = __riscv_vslideup_vx_i64m2(ones, pf, s, vl);
                vint64m2_t prod = __riscv_vmul_vv_i64m2(pf, shifted, vl);
                pf = __riscv_vrem_vx_i64m2(prod, modll, vl);
            }

            vint64m2_t running = __riscv_vmul_vx_i64m2(pf, running_prev, vl);
            running = __riscv_vrem_vx_i64m2(running, modll, vl);

            vint64m2_t sum = running;
            vint64m2_t zeros = __riscv_vmv_v_x_i64m2(0, vl);
            for (size_t s = 1; s < vl; s <<= 1) {
                vint64m2_t shifted = __riscv_vslideup_vx_i64m2(zeros, sum, s, vl);
                sum = __riscv_vadd_vv_i64m2(sum, shifted, vl);
            }
            sum = __riscv_vadd_vx_i64m2(sum, sum_prev, vl);

            if (top_row) {
                vint32m1_t vtop32 = __riscv_vle32_v_i32m1((const int32_t *)(top_row + c), vl);
                vint64m2_t vtop64 = __riscv_vwadd_vx_i64m2(vtop32, 0, vl);
                sum = __riscv_vadd_vv_i64m2(sum, vtop64, vl);
            }

            sum = __riscv_vrem_vx_i64m2(sum, modll, vl);
            vint32m1_t vout = __riscv_vnsra_wx_i32m1(sum, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vout, vl);

            int last = c + (int)vl - 1;
            int top_last = top_row ? top_row[last] : 0;
            int ps_last = dst_row[last] - top_last;
            ps_last %= mod;
            if (ps_last < 0) {
                ps_last += mod;
            }

            int running_last;
            if (vl > 1) {
                int prev = last - 1;
                int top_prev = top_row ? top_row[prev] : 0;
                int ps_prev = dst_row[prev] - top_prev;
                ps_prev %= mod;
                if (ps_prev < 0) {
                    ps_prev += mod;
                }
                running_last = ps_last - ps_prev;
            } else {
                running_last = ps_last - (int)sum_prev;
            }
            running_last %= mod;
            if (running_last < 0) {
                running_last += mod;
            }

            sum_prev = (long long)ps_last;
            running_prev = (long long)running_last;
            c += (int)vl;
        }
    }
}
