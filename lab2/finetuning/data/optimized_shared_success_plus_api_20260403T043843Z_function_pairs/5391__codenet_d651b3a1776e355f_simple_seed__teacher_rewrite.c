/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5391
 * Dataset record id: teacher::codenet_d651b3a1776e355f_simple_seed::grounded_direct_v1
 * sample_id: codenet_d651b3a1776e355f_simple_seed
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
int erase_value_inplace(int *H, int n, int p) {
    int point = 0;
    int i = 0;
    while (i < n) {
        int v = H[i];
        H[point] = v;
        point += (v != p);
        ++i;
    }
    return point;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int erase_value_inplace(int *H, int n, int p)
{
    if (n <= 0) return 0;

    int point = 0;
    const int last_is_p = (H[n - 1] == p);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(H + i), vl);

        vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(v, p, vl);
        size_t cnt = __riscv_vcpop_m_b32(keep, vl);

        if (cnt) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, keep, vl);
            __riscv_vse32_v_i32m1((int32_t *)(H + point), packed, cnt);
            point += (int)cnt;
        }

        i += (int)vl;
    }

    if (last_is_p && point < n) {
        H[point] = p;
    }
    return point;
}
