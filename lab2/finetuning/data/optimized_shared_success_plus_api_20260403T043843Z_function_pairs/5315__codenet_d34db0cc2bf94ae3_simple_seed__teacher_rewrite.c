/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5315
 * Dataset record id: teacher::codenet_d34db0cc2bf94ae3_simple_seed::grounded_direct_v1
 * sample_id: codenet_d34db0cc2bf94ae3_simple_seed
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
int first_square_reach_flags(int *arr, int n) {
    int i = 1;
    while (i < n) {
        int v = arr[i];
        arr[i] = (i * i >= v);
        i++;
    }
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int first_square_reach_flags(int *arr, int n)
{
    int i = 1;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vind_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vind = __riscv_vreinterpret_v_u32m1_i32m1(vind_u);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vind, vind, vl);

        vbool32_t m = __riscv_vmsge_vv_i32m1_b32(vsq, vin, vl);
        vint32m1_t vres = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vres, vl);

        i += (int)vl;
    }
    return i;
}
