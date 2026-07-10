/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4161
 * Dataset record id: teacher::codenet_a0052605c639c28c_variant_b::grounded_direct_v1
 * sample_id: codenet_a0052605c639c28c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
int convex_polygon_occupancy_grid(const float *poly, int n, int height, int width,
                                  float x0, float y0, float dx, float dy,
                                  unsigned char *grid) {
    if (!poly || !grid || n < 3 || height <= 0 || width <= 0 || dx == 0.0f || dy == 0.0f) {
        return -1;
    }

    for (int y = 0; y < height; ++y) {
        unsigned char *row = grid + y * width;
        float py = y0 + ((float)y + 0.5f) * dy;

        for (int x = 0; x < width; ++x) {
            float px = x0 + ((float)x + 0.5f) * dx;
            int inside = 1;
            float ref_sign = 0.0f;

            for (int i = 0; i < n; ++i) {
                int j = (i + 1 == n) ? 0 : (i + 1);
                const float *a = poly + 2 * i;
                const float *b = poly + 2 * j;

                float ex = b[0] - a[0];
                float ey = b[1] - a[1];
                float vx = px - a[0];
                float vy = py - a[1];
                float cross = ex * vy - ey * vx;

                if (cross != 0.0f) {
                    if (ref_sign == 0.0f) {
                        ref_sign = cross;
                    } else if ((ref_sign > 0.0f && cross < 0.0f) || (ref_sign < 0.0f && cross > 0.0f)) {
                        inside = 0;
                        break;
                    }
                }
            }

            row[x] = (unsigned char)(inside ? 1 : 0);
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int convex_polygon_occupancy_grid(const float *poly, int n, int height, int width, float x0, float y0, float dx, float dy, unsigned char *grid)
{
    if (!poly || !grid || n < 3 || height <= 0 || width <= 0 || dx == 0.0f || dy == 0.0f) {
        return -1;
    }

    for (int y = 0; y < height; ++y) {
        unsigned char *row = grid + (size_t)y * (size_t)width;
        float py = y0 + ((float)y + 0.5f) * dy;

        for (int x = 0; x < width;) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(width - x));

            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vuint32m4_t vx = __riscv_vadd_vx_u32m4(vid, (uint32_t)x, vl);
            vfloat32m4_t vxf = __riscv_vfcvt_f_xu_v_f32m4(vx, vl);
            vxf = __riscv_vfadd_vf_f32m4(vxf, 0.5f, vl);
            vfloat32m4_t vpx = __riscv_vfmul_vf_f32m4(vxf, dx, vl);
            vpx = __riscv_vfadd_vf_f32m4(vpx, x0, vl);

            vbool8_t inside = __riscv_vmsne_vx_u32m4_b8(vx, 0xffffffffu, vl);
            vfloat32m4_t vref = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            for (int i = 0; i < n; ++i) {
                int j = (i + 1 == n) ? 0 : (i + 1);
                const float *a = poly + 2 * i;
                const float *b = poly + 2 * j;

                float ex = b[0] - a[0];
                float ey = b[1] - a[1];
                float c = ey * a[0] + ex * (py - a[1]);

                vfloat32m4_t vcross = __riscv_vfmul_vf_f32m4(vpx, -ey, vl);
                vcross = __riscv_vfadd_vf_f32m4(vcross, c, vl);

                vbool8_t mnz = __riscv_vmfne_vf_f32m4_b8(vcross, 0.0f, vl);
                vbool8_t mref0 = __riscv_vmfeq_vf_f32m4_b8(vref, 0.0f, vl);

                vbool8_t mactive = __riscv_vmand_mm_b8(inside, mnz, vl);
                vbool8_t mset = __riscv_vmand_mm_b8(mactive, mref0, vl);

                vbool8_t mrefnz = __riscv_vmnot_m_b8(mref0, vl);
                vbool8_t mcheck = __riscv_vmand_mm_b8(mactive, mrefnz, vl);

                vfloat32m4_t vprod = __riscv_vfmul_vv_f32m4(vref, vcross, vl);
                vbool8_t mprodneg = __riscv_vmflt_vf_f32m4_b8(vprod, 0.0f, vl);
                vbool8_t mmis = __riscv_vmand_mm_b8(mcheck, mprodneg, vl);

                vbool8_t nmis = __riscv_vmnot_m_b8(mmis, vl);
                inside = __riscv_vmand_mm_b8(inside, nmis, vl);
                vref = __riscv_vmerge_vvm_f32m4(vref, vcross, mset, vl);

                if (__riscv_vcpop_m_b8(inside, vl) == 0) {
                    break;
                }
            }

            vuint8m1_t vout = __riscv_vmv_v_x_u8m1(0, vl);
            vout = __riscv_vadd_vx_u8m1_m(inside, vout, 1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(row + x), vout, vl);
            x += (int)vl;
        }
    }

    return 0;
}
