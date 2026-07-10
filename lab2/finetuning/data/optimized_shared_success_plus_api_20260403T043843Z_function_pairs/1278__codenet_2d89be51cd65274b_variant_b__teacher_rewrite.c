/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1278
 * Dataset record id: teacher::codenet_2d89be51cd65274b_variant_b::grounded_direct_v1
 * sample_id: codenet_2d89be51cd65274b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_balanced_neighborhoods(const int *matrix, int rows, int cols, int stride, int tolerance)
{
    if (!matrix || rows < 3 || cols < 3 || stride < cols || tolerance < 0) {
        return 0;
    }

    int cnt = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * stride;
        const int *mid = matrix + r * stride;
        const int *down = matrix + (r + 1) * stride;

        for (int c = 1; c < cols - 1; ++c) {
            int sum =
                up[c - 1] + up[c] + up[c + 1] +
                mid[c - 1] + mid[c] + mid[c + 1] +
                down[c - 1] + down[c] + down[c + 1];

            int diff = mid[c] * 9 - sum;
            if (diff < 0) {
                diff = -diff;
            }

            if (diff <= tolerance) {
                cnt++;
            }
        }
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_balanced_neighborhoods(const int *matrix, int rows, int cols, int stride, int tolerance)
{
    if (!matrix || rows < 3 || cols < 3 || stride < cols || tolerance < 0) {
        return 0;
    }

    const int interior = cols - 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * stride;
        const int *mid = matrix + r * stride;
        const int *down = matrix + (r + 1) * stride;

        for (int offset = 0; offset < interior; offset += (int)vlmax) {
            const uint32_t remaining = (uint32_t)(interior - offset);
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
            const int c = 1 + offset;

            vint32m1_t vsum = __riscv_vle32_v_i32m1_m(m_active, up + c - 1, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, up + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c - 1, vlmax), vlmax);
            const vint32m1_t vmid = __riscv_vle32_v_i32m1_m(m_active, mid + c, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vmid, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, mid + c + 1, vlmax), vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c - 1, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c, vlmax), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1_m(m_active, down + c + 1, vlmax), vlmax);

            const vint32m1_t vmid9 = __riscv_vmul_vx_i32m1(vmid, 9, vlmax);
            const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vmid9, vsum, vlmax);
            const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vlmax);
            const vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vlmax);
            const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vlmax);

            const vbool32_t m_ok = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vlmax);
            const vbool32_t m_inc = __riscv_vmand_mm_b32(m_active, m_ok, vlmax);
            vcnt_acc = __riscv_vadd_vv_i32m1_m(m_inc, vcnt_acc, vone, vlmax);
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vcnt);
}
