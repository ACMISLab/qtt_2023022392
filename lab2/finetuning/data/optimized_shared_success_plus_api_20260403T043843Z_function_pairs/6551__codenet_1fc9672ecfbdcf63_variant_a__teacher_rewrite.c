/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6551
 * Dataset record id: teacher::codenet_1fc9672ecfbdcf63_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1fc9672ecfbdcf63_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int strided_match_reduce(const int *a, const int *b, int n, int step, int bias) {
    if (a == 0 || b == 0 || n <= 0) return 0;
    if (step <= 0) step = 1;

    int total = 0;
    for (int i = 0; i < n; ++i) {
        int ai = a[i];
        int hits = 0;
        int local = 0;

        for (int j = 0; j < n; ++j) {
            int bj = b[(j * step) % n];
            if (ai == bj) {
                hits++;
                local += (j + 1);
            } else if (ai > bj) {
                local += ai - bj;
            } else {
                local -= ((bj - ai) & 1);
            }
        }

        if (hits > 0) {
            total += local + hits * bias;
        } else {
            total -= (i + 1);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_match_reduce(const int *a, const int *b, int n, int step, int bias)
{
    if (a == 0 || b == 0 || n <= 0)
        return 0;
    if (step <= 0)
        step = 1;

    const size_t vn = (size_t)n;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int *tmp = 0;
    int *tmp_heap = 0;
    if (vn <= 4096) {
        tmp = (int *)__builtin_alloca(vn * 2 * sizeof(int));
    } else {
        tmp_heap = (int *)malloc(vn * 2 * sizeof(int));
        tmp = tmp_heap;
    }

    if (!tmp) {
        int total_fallback = 0;
        int st = step;
        for (int i = 0; i < n; ++i) {
            int ai = a[i];
            int hits = 0;
            int local = 0;
            for (int j = 0; j < n; ++j) {
                int bj = b[(j * st) % n];
                if (ai == bj) {
                    hits++;
                    local += (j + 1);
                } else if (ai > bj) {
                    local += ai - bj;
                } else {
                    local -= ((bj - ai) & 1);
                }
            }
            if (hits > 0) {
                total_fallback += local + hits * bias;
            } else {
                total_fallback -= (i + 1);
            }
        }
        return total_fallback;
    }

    int *bperm = tmp;
    int *idx_arr = tmp + n;

    int step_mod = step % n;
    int idx = 0;
    for (int j = 0; j < n; ++j) {
        bperm[j] = b[idx];
        idx_arr[j] = j + 1;
        idx += step_mod;
        if (idx >= n)
            idx -= n;
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        int ai = a[i];
        vint32m1_t vacc_local = vzero;
        vint32m1_t vacc_hits = vzero;

        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(bperm + j), vl);
            vint32m1_t vai = __riscv_vmv_v_x_i32m1(ai, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vai, vb, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);
            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);
            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);

            vint32m1_t vj1 = __riscv_vle32_v_i32m1((const int32_t *)(idx_arr + j), vl);
            vacc_local = __riscv_vadd_vv_i32m1_m(meq, vacc_local, vj1, vl);
            vacc_local = __riscv_vadd_vv_i32m1_m(mgt, vacc_local, vdiff, vl);

            vint32m1_t vb_ai = __riscv_vsub_vx_i32m1(vb, ai, vl);
            vint32m1_t vlsb = __riscv_vand_vx_i32m1(vb_ai, 1, vl);
            vint32m1_t vneg_lsb = __riscv_vneg_v_i32m1(vlsb, vl);
            vacc_local = __riscv_vadd_vv_i32m1_m(mlt, vacc_local, vneg_lsb, vl);

            vacc_hits = __riscv_vadd_vx_i32m1_m(meq, vacc_hits, 1, vl);
            j += (int)vl;
        }

        vint32m1_t vlocal_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc_local, vzero, vlmax);
        vint32m1_t vhits_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc_hits, vzero, vlmax);
        int local = __riscv_vmv_x_s_i32m1_i32(vlocal_sum);
        int hits = __riscv_vmv_x_s_i32m1_i32(vhits_sum);

        if (hits > 0) {
            total += local + hits * bias;
        } else {
            total -= (i + 1);
        }
    }

    if (tmp_heap)
        free(tmp_heap);
    return total;
}
