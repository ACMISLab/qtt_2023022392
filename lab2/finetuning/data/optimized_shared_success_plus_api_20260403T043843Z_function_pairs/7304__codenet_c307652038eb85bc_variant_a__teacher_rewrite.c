/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7304
 * Dataset record id: teacher::codenet_c307652038eb85bc_variant_a::grounded_direct_v1
 * sample_id: codenet_c307652038eb85bc_variant_a
 * split: test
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
int reduce_with_periodic_suppression(const int *a, int n, int *state) {
    if (n <= 0) {
        return 0;
    }

    int score = 0;

    for (int i = 0; i < n; ++i) {
        state[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (state[i] == 0) {
            continue;
        }

        int pivot = a[i];
        if (pivot < 0) {
            state[i] = 0;
            continue;
        }

        score += pivot;
        int step = (pivot % 5) + 1;

        for (int j = i + step; j < n; j += step) {
            int v = a[j];
            if (v <= pivot) {
                state[j] = 0;
            } else if (v - pivot > 20 && state[j] != 0) {
                state[j] = 2;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (state[i] == 2) {
            score += a[i] / 2;
        } else if (state[i] == 0 && a[i] > 0) {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_with_periodic_suppression(const int *a, int n, int *state)
{
    if (n <= 0) {
        return 0;
    }

    int score = 0;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(state + i), ones, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        if (state[i] == 0) {
            continue;
        }

        int pivot = a[i];
        if (pivot < 0) {
            state[i] = 0;
            continue;
        }

        score += pivot;
        int step = (pivot % 5) + 1;

        for (int j = i + step; j < n; j += step) {
            int v = a[j];
            if (v <= pivot) {
                state[j] = 0;
            } else if (v - pivot > 20 && state[j] != 0) {
                state[j] = 2;
            }
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vhalf_sum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcount_sum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(state + i), vl);

        vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vs, 2, vl);
        vint32m1_t half_all = __riscv_vsra_vx_i32m1(va, 1, vl);
        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t half = __riscv_vmerge_vvm_i32m1(zero, half_all, m2, vl);
        vhalf_sum = __riscv_vadd_vv_i32m1(vhalf_sum, half, vl);

        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vs, 0, vl);
        vbool32_t mp = __riscv_vmsgt_vx_i32m1_b32(va, 0, vl);
        vbool32_t mcount = __riscv_vmand_mm_b32(m0, mp, vl);
        vint32m1_t ones = __riscv_vmerge_vxm_i32m1(zero, 1, mcount, vl);
        vcount_sum = __riscv_vadd_vv_i32m1(vcount_sum, ones, vl);

        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlred);
    vint32m1_t red_half = __riscv_vredsum_vs_i32m1_i32m1(vhalf_sum, vzero, vlred);
    vint32m1_t red_count = __riscv_vredsum_vs_i32m1_i32m1(vcount_sum, vzero, vlred);
    score += __riscv_vmv_x_s_i32m1_i32(red_half);
    score -= __riscv_vmv_x_s_i32m1_i32(red_count);

    return score;
}
