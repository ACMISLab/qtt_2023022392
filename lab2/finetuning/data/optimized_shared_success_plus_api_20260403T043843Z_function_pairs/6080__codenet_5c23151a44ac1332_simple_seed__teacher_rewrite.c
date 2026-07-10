/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6080
 * Dataset record id: teacher::codenet_5c23151a44ac1332_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5c23151a44ac1332_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int compact_nonzero_indices(int *restrict arr, int n) {
    int cou = 0;
    for (int i = 2; i < n; ++i) {
        int flag = (arr[i] != 0);
        arr[cou] = flag ? i : arr[cou];
        cou += flag;
    }
    return cou;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_nonzero_indices(int *restrict arr, int n)
{
    int cou = 0;

    for (int i = 2; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t cnt = __riscv_vcpop_m_b32(m, vl);

        if (cnt) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t packed = __riscv_vcompress_vm_u32m1(idx, m, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(arr + cou), packed, cnt);
            cou += (int)cnt;
        }

        i += (int)vl;
    }

    return cou;
}
