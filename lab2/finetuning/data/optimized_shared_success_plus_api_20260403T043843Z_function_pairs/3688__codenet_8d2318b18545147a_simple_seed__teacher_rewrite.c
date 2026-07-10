/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3688
 * Dataset record id: teacher::codenet_8d2318b18545147a_simple_seed::grounded_direct_v1
 * sample_id: codenet_8d2318b18545147a_simple_seed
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
int simple_seed(int n, int tax, const int *arr, int len)
{
    int i = 0;
    int found = 0;
    int result = 0;
    while (i < len)
    {
        int v = arr[i] + tax;
        int is_match = (v == n);
        result = is_match ? i : result;
        found |= is_match;
        ++i;
    }
    return found ? result : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int tax, const int *arr, int len)
{
    if (len <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(-1, vlmax);

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vv = __riscv_vadd_vx_i32m1(va, (int32_t)tax, vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vv, (int32_t)n, vl);

        vuint32m1_t voffs = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vid_u = __riscv_vadd_vx_u32m1(voffs, (unsigned int)i, vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vneg1, vid, meq, vl);
        vbest = __riscv_vmax_vv_i32m1(vbest, vsel, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vneg1, vlmax);
    int result = __riscv_vmv_x_s_i32m1_i32(vred);
    return (result < 0) ? 0 : result;
}
