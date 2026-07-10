/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1692
 * Dataset record id: teacher::codenet_3c39efd0faac1d40_simple_seed::grounded_direct_v1
 * sample_id: codenet_3c39efd0faac1d40_simple_seed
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
int simple_seed(int *v, int i) {
    if (v[i] == -1) return 0;
    int val = v[i], cnt = 1, active = 1;
    for (int j = i + 1; j < 5; ++j) {
        int same = (v[j] == val);
        cnt += active * same;
        active *= same;
    }
    if (cnt >= 3) {
        for (int k = 0; k < cnt; ++k) v[i + k] = -1;
        return cnt * val;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *v, int i)
{
    int val0 = v[i];
    if (val0 == -1) return 0;

    int rem = 5 - i;
    if (rem <= 2) {
        return 0;
    }

    size_t vl_init = __riscv_vsetvl_e32m1((size_t)rem);
    vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl_init);
    vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(vv, val0, vl_init);
    long first = __riscv_vfirst_m_b32(mismatch, vl_init);
    int cnt = (first < 0) ? rem : (int)first;

    if (cnt >= 3) {
        int32_t *base = (int32_t *)v + i;
        for (int off = 0; off < cnt; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - off));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(base + off, vneg1, vl);
            off += (int)vl;
        }
        return cnt * val0;
    }

    return 0;
}
