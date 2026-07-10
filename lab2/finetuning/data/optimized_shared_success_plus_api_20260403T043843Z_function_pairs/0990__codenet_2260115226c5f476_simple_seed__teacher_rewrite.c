/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0990
 * Dataset record id: teacher::codenet_2260115226c5f476_simple_seed::grounded_direct_v1
 * sample_id: codenet_2260115226c5f476_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int sum_prefix_compare(const int *d, int V, int s) {
    int sum = 0;
    for (int i = 0; i < V; i++) {
        if (d[i] < 0) {
            break;
        }
        sum += d[i];
    }
    return sum > s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_prefix_compare(const int *d, int V, int s)
{
    if (V <= 0) {
        return 0 > s;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int sum_tail = 0;
    int i = 0;
    while (i < V) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        ptrdiff_t first = __riscv_vfirst_m_b32(mneg, vl);
        if (first < 0) {
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
            continue;
        }

        for (ptrdiff_t k = 0; k < first; k++) {
            sum_tail += d[i + (int)k];
        }
        break;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = (int)__riscv_vmv_x_s_i32m1_i32(vs) + sum_tail;
    return sum > s;
}
