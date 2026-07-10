/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1244
 * Dataset record id: teacher::codenet_2c4aee1eb0718b8e_variant_a::grounded_direct_v1
 * sample_id: codenet_2c4aee1eb0718b8e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int count_stride_prefix_hits(const int *arr, int len, int stride, int target) {
    if (len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int cnt = 0;
    for (int i = 0; i < len; i++) {
        int sum = 0;
        for (int j = i, step = 0; j < len && step < 10; j += stride, step++) {
            sum += *(arr + j);
            if (sum > target) {
                break;
            }
            if (sum == target) {
                cnt++;
                break;
            }
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_prefix_hits(const int *arr, int len, int stride, int target)
{
    if (len <= 0) return 0;
    if (stride <= 0) stride = 1;

    int cnt = 0;
    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)len - i);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = vzero;
        vint32m1_t vhit = vzero;

        vbool32_t active = __riscv_vmseq_vv_i32m1_b32(vsum, vsum, vl);

        for (int step = 0; step < 10; ++step) {
            int base = (int)i + step * stride;
            if (base >= len) break;

            size_t step_vl = (size_t)len - (size_t)base;
            if (step_vl > vl) step_vl = vl;

            vbool32_t inrange = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)step_vl, vl);
            active = __riscv_vmand_mm_b32(active, inrange, vl);

            vint32m1_t vsrc = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(arr + base), vl);
            vsum = __riscv_vadd_vv_i32m1_m(active, vsum, vsrc, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vsum, target, vl);
            vbool32_t mhit = __riscv_vmand_mm_b32(active, meq, vl);
            vhit = __riscv_vadd_vx_i32m1_m(mhit, vhit, 1, vl);

            vbool32_t mdone = __riscv_vmor_mm_b32(meq, mgt, vl);
            active = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(mdone, vl), vl);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vhit, vzero, vl);
        cnt += __riscv_vmv_x_s_i32m1_i32(vred);

        i += vl;
    }

    return cnt;
}
