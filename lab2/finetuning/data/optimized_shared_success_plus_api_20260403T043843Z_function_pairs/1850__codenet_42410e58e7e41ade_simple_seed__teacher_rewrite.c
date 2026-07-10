/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1850
 * Dataset record id: teacher::codenet_42410e58e7e41ade_simple_seed::grounded_direct_v1
 * sample_id: codenet_42410e58e7e41ade_simple_seed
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
int accumulate_positive_until_nonpositive(const int *arr, int n) {
    int ret = 0;
    int rec = 0;
    int i = 0;
    while (i < n && (rec = *(arr + i)) > 0) {
        ret += rec;
        ++i;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_positive_until_nonpositive(const int *arr, int n)
{
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vbool32_t m_nonpos = __riscv_vmsle_vx_i32m1_b32(v, 0, vl);
        long idx = __riscv_vfirst_m_b32(m_nonpos, vl);
        if (idx >= 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m_keep = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)idx, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m_keep, vacc, v, vl);
            break;
        }

        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum0 = 0;
    __riscv_vse32_v_i32m1(&sum0, vsum, (size_t)1);
    return (int)sum0;
}
