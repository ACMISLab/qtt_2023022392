/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0865
 * Dataset record id: teacher::codenet_159a852472ec6cb9_simple_seed::grounded_direct_v1
 * sample_id: codenet_159a852472ec6cb9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int segment_all_equal_nonzero(const int *restrict S, int cols, int r, int j, int len) {
    int row_base = r * cols;
    int temp = S[row_base + j];
    int ok = (temp != 0);
    for (int k = j; k < j + len; ++k) {
        ok = ok & (temp == S[row_base + k]);
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int segment_all_equal_nonzero(const int *restrict S, int cols, int r, int j, int len)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    int row_base = r * cols;
    const int32_t *base = (const int32_t *)(S + row_base + j);

    int32_t temp = base[0];
    if (temp == 0) return 0;
    if (len <= 0) return 1;

    size_t vl = __riscv_vsetvl_e32m1((size_t)len);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
    vint32m1_t vfill = __riscv_vmv_v_x_i32m1(temp, vl);

    int offset = 0;
    while (offset < len) {
        size_t remaining = (size_t)(len - offset);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, base + offset, vl);
        vbool32_t m_ne = __riscv_vmsne_vx_i32m1_b32(v, temp, vl);
        vuint32m1_t vmis = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_ne, vl);
        vmis = __riscv_vmerge_vvm_u32m1(vzero, vmis, m, vl);
        acc = __riscv_vadd_vv_u32m1(acc, vmis, vl);

        offset += (int)vl;
    }

    vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, (size_t)1);
    vuint32m1_t sum_v = __riscv_vredsum_vs_u32m1_u32m1(acc, z, vl);
    uint32_t sum = 0;
    __riscv_vse32_v_u32m1(&sum, sum_v, (size_t)1);
    return sum == 0;
}
