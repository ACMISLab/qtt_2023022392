/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2633
 * Dataset record id: teacher::codenet_601e4705a2baeb3b_variant_b::grounded_direct_v1
 * sample_id: codenet_601e4705a2baeb3b_variant_b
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
void binary_neighborhood_mix(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * dst_stride + c] = 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            long long center_ll = src[r * src_stride + c];
            if (center_ll < 0) {
                center_ll = -center_ll;
            }

            unsigned int n = (unsigned int)center_ll;
            int bits[10];
            for (int i = 0; i < 10; ++i) {
                bits[i] = (int)(n % 2u);
                n = n / 2u;
            }

            int acc = 0;
            int k = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    long long v = src[(r + dr) * src_stride + (c + dc)];
                    if (v < 0) {
                        v = -v;
                    }
                    acc += (int)(v % 16ll) * bits[k];
                    ++k;
                }
            }

            acc += bits[9] * (int)(center_ll % 31ll);
            dst[r * dst_stride + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void binary_neighborhood_mix(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), vzero, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *top = src + (r - 1) * src_stride;
        const int *mid = src + r * src_stride;
        const int *bot = src + (r + 1) * src_stride;
        int *drow = dst + r * dst_stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
            vuint32m1_t vacc = vzero_u;

            vint32m1_t vcenter_s = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
            vint32m1_t vcenter_sign = __riscv_vsra_vx_i32m1(vcenter_s, 31, vl);
            vuint32m1_t vcenter_mask = __riscv_vreinterpret_v_i32m1_u32m1(vcenter_sign);
            vuint32m1_t vcenter_u = __riscv_vreinterpret_v_i32m1_u32m1(vcenter_s);
            vuint32m1_t vcenter_abs = __riscv_vsub_vv_u32m1(
                __riscv_vxor_vv_u32m1(vcenter_u, vcenter_mask, vl),
                vcenter_mask,
                vl
            );

            // top-left
            vint32m1_t vtl_s = __riscv_vle32_v_i32m1((const int32_t *)(top + (c - 1)), vl);
            vint32m1_t vtl_sign = __riscv_vsra_vx_i32m1(vtl_s, 31, vl);
            vuint32m1_t vtl_mask = __riscv_vreinterpret_v_i32m1_u32m1(vtl_sign);
            vuint32m1_t vtl_u = __riscv_vreinterpret_v_i32m1_u32m1(vtl_s);
            vuint32m1_t vtl_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vtl_u, vtl_mask, vl), vtl_mask, vl);
            vuint32m1_t vtl_mod16 = __riscv_vand_vx_u32m1(vtl_abs, 15u, vl);

            // top
            vint32m1_t vt_s = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
            vint32m1_t vt_sign = __riscv_vsra_vx_i32m1(vt_s, 31, vl);
            vuint32m1_t vt_mask = __riscv_vreinterpret_v_i32m1_u32m1(vt_sign);
            vuint32m1_t vt_u = __riscv_vreinterpret_v_i32m1_u32m1(vt_s);
            vuint32m1_t vt_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vt_u, vt_mask, vl), vt_mask, vl);
            vuint32m1_t vt_mod16 = __riscv_vand_vx_u32m1(vt_abs, 15u, vl);

            // top-right
            vint32m1_t vtr_s = __riscv_vle32_v_i32m1((const int32_t *)(top + (c + 1)), vl);
            vint32m1_t vtr_sign = __riscv_vsra_vx_i32m1(vtr_s, 31, vl);
            vuint32m1_t vtr_mask = __riscv_vreinterpret_v_i32m1_u32m1(vtr_sign);
            vuint32m1_t vtr_u = __riscv_vreinterpret_v_i32m1_u32m1(vtr_s);
            vuint32m1_t vtr_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vtr_u, vtr_mask, vl), vtr_mask, vl);
            vuint32m1_t vtr_mod16 = __riscv_vand_vx_u32m1(vtr_abs, 15u, vl);

            // mid-left
            vint32m1_t vml_s = __riscv_vle32_v_i32m1((const int32_t *)(mid + (c - 1)), vl);
            vint32m1_t vml_sign = __riscv_vsra_vx_i32m1(vml_s, 31, vl);
            vuint32m1_t vml_mask = __riscv_vreinterpret_v_i32m1_u32m1(vml_sign);
            vuint32m1_t vml_u = __riscv_vreinterpret_v_i32m1_u32m1(vml_s);
            vuint32m1_t vml_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vml_u, vml_mask, vl), vml_mask, vl);
            vuint32m1_t vml_mod16 = __riscv_vand_vx_u32m1(vml_abs, 15u, vl);

            // mid
            vuint32m1_t vm_mod16 = __riscv_vand_vx_u32m1(vcenter_abs, 15u, vl);

            // mid-right
            vint32m1_t vmr_s = __riscv_vle32_v_i32m1((const int32_t *)(mid + (c + 1)), vl);
            vint32m1_t vmr_sign = __riscv_vsra_vx_i32m1(vmr_s, 31, vl);
            vuint32m1_t vmr_mask = __riscv_vreinterpret_v_i32m1_u32m1(vmr_sign);
            vuint32m1_t vmr_u = __riscv_vreinterpret_v_i32m1_u32m1(vmr_s);
            vuint32m1_t vmr_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vmr_u, vmr_mask, vl), vmr_mask, vl);
            vuint32m1_t vmr_mod16 = __riscv_vand_vx_u32m1(vmr_abs, 15u, vl);

            // bot-left
            vint32m1_t vbl_s = __riscv_vle32_v_i32m1((const int32_t *)(bot + (c - 1)), vl);
            vint32m1_t vbl_sign = __riscv_vsra_vx_i32m1(vbl_s, 31, vl);
            vuint32m1_t vbl_mask = __riscv_vreinterpret_v_i32m1_u32m1(vbl_sign);
            vuint32m1_t vbl_u = __riscv_vreinterpret_v_i32m1_u32m1(vbl_s);
            vuint32m1_t vbl_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vbl_u, vbl_mask, vl), vbl_mask, vl);
            vuint32m1_t vbl_mod16 = __riscv_vand_vx_u32m1(vbl_abs, 15u, vl);

            // bot
            vint32m1_t vb_s = __riscv_vle32_v_i32m1((const int32_t *)(bot + c), vl);
            vint32m1_t vb_sign = __riscv_vsra_vx_i32m1(vb_s, 31, vl);
            vuint32m1_t vb_mask = __riscv_vreinterpret_v_i32m1_u32m1(vb_sign);
            vuint32m1_t vb_u = __riscv_vreinterpret_v_i32m1_u32m1(vb_s);
            vuint32m1_t vb_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vb_u, vb_mask, vl), vb_mask, vl);
            vuint32m1_t vb_mod16 = __riscv_vand_vx_u32m1(vb_abs, 15u, vl);

            // bot-right
            vint32m1_t vbr_s = __riscv_vle32_v_i32m1((const int32_t *)(bot + (c + 1)), vl);
            vint32m1_t vbr_sign = __riscv_vsra_vx_i32m1(vbr_s, 31, vl);
            vuint32m1_t vbr_mask = __riscv_vreinterpret_v_i32m1_u32m1(vbr_sign);
            vuint32m1_t vbr_u = __riscv_vreinterpret_v_i32m1_u32m1(vbr_s);
            vuint32m1_t vbr_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vbr_u, vbr_mask, vl), vbr_mask, vl);
            vuint32m1_t vbr_mod16 = __riscv_vand_vx_u32m1(vbr_abs, 15u, vl);

            vuint32m1_t vtmp;
            vuint32m1_t vbit;
            vbool32_t m;

            // bit 0 -> top-left
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 0, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vtl_mod16, m, vl), vl);

            // bit 1 -> top
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 1, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vt_mod16, m, vl), vl);

            // bit 2 -> top-right
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 2, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vtr_mod16, m, vl), vl);

            // bit 3 -> mid-left
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 3, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vml_mod16, m, vl), vl);

            // bit 4 -> mid
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 4, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vm_mod16, m, vl), vl);

            // bit 5 -> mid-right
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 5, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vmr_mod16, m, vl), vl);

            // bit 6 -> bot-left
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 6, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vbl_mod16, m, vl), vl);

            // bit 7 -> bot
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 7, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vb_mod16, m, vl), vl);

            // bit 8 -> bot-right
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 8, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vbr_mod16, m, vl), vl);

            // bit 9 -> center % 31
            vtmp = __riscv_vsrl_vx_u32m1(vcenter_abs, 9, vl);
            vbit = __riscv_vand_vx_u32m1(vtmp, 1u, vl);
            m = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vuint32m1_t vmod31 = __riscv_vremu_vx_u32m1(vcenter_abs, 31u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, __riscv_vmerge_vvm_u32m1(vzero_u, vmod31, m, vl), vl);

            __riscv_vse32_v_u32m1((uint32_t *)(drow + c), vacc, vl);
            c += (int)vl;
        }
    }
}
