/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2210
 * Dataset record id: teacher::codenet_5050c72b462be9fe_variant_b::grounded_direct_v1
 * sample_id: codenet_5050c72b462be9fe_variant_b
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
int neighborhood_subtractive_gcd_filter(const int *src, int *dst, int rows, int cols, int stride) {
    int r = 0;
    long long checksum = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            int center = src[idx];

            if (center < 0) {
                if (center == (-2147483647 - 1)) {
                    center = 2147483647;
                } else {
                    center = -center;
                }
            }

            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = center;
            } else {
                int up = src[idx - stride];
                int down = src[idx + stride];
                int left = src[idx - 1];
                int right = src[idx + 1];

                if (up < 0) up = (up == (-2147483647 - 1)) ? 2147483647 : -up;
                if (down < 0) down = (down == (-2147483647 - 1)) ? 2147483647 : -down;
                if (left < 0) left = (left == (-2147483647 - 1)) ? 2147483647 : -left;
                if (right < 0) right = (right == (-2147483647 - 1)) ? 2147483647 : -right;

                int neighbor_avg = (up + down + left + right) / 4;
                int a = center + 1;
                int b = neighbor_avg + 1;

                while (a != b) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }

                dst[idx] = a;
            }

            checksum += dst[idx];
            c++;
        }
        r++;
    }

    if (checksum > 2147483647LL) return 2147483647;
    if (checksum < -2147483647LL - 1LL) return -2147483647 - 1;
    return (int)checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_subtractive_gcd_filter(const int *src, int *dst, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    const int int_min = (-2147483647 - 1);
    const int int_max = 2147483647;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const int vlmax_i = (int)vlmax;

    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    long long tail_sum = 0;

    for (int r = 0; r < rows; ++r) {
        const int row_base = r * stride;

        if (r == 0 || r == rows - 1) {
            int c = 0;
            for (; c + vlmax_i <= cols; c += vlmax_i) {
                vint32m1_t vcenter = __riscv_vle32_v_i32m1(src + row_base + c, vlmax);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vlmax);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vcenter, __riscv_vneg_v_i32m1(vcenter, vlmax), mneg, vlmax);
                vabs = __riscv_vsub_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vcenter, int_min, vlmax), vabs, 1, vlmax);

                __riscv_vse32_v_i32m1(dst + row_base + c, vabs, vlmax);

                vint64m2_t vabs64 = __riscv_vwadd_vx_i64m2(vabs, 0, vlmax);
                vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vabs64, vlmax);
            }

            for (; c < cols; ++c) {
                const int idx = row_base + c;
                int center = src[idx];
                if (center < 0) {
                    center = (center == int_min) ? int_max : -center;
                }
                dst[idx] = center;
                tail_sum += (long long)center;
            }
            continue;
        }

        if (cols > 0) {
            const int idx0 = row_base;
            int center = src[idx0];
            if (center < 0) {
                center = (center == int_min) ? int_max : -center;
            }
            dst[idx0] = center;
            tail_sum += (long long)center;
        }

        const int *rowp = src + (r - 1) * stride;
        const int *rowc = src + row_base;
        const int *rown = src + (r + 1) * stride;

        int c = 1;
        const int inner_end = cols - 1;
        for (; c + vlmax_i <= inner_end; c += vlmax_i) {
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(rowc + c, vlmax);
            vint32m1_t vup = __riscv_vle32_v_i32m1(rowp + c, vlmax);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(rown + c, vlmax);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(rowc + c - 1, vlmax);
            vint32m1_t vright = __riscv_vle32_v_i32m1(rowc + c + 1, vlmax);

            vbool32_t mneg_c = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vlmax);
            vbool32_t mneg_u = __riscv_vmslt_vx_i32m1_b32(vup, 0, vlmax);
            vbool32_t mneg_d = __riscv_vmslt_vx_i32m1_b32(vdown, 0, vlmax);
            vbool32_t mneg_l = __riscv_vmslt_vx_i32m1_b32(vleft, 0, vlmax);
            vbool32_t mneg_r = __riscv_vmslt_vx_i32m1_b32(vright, 0, vlmax);

            vint32m1_t vc_abs = __riscv_vmerge_vvm_i32m1(vcenter, __riscv_vneg_v_i32m1(vcenter, vlmax), mneg_c, vlmax);
            vint32m1_t vu_abs = __riscv_vmerge_vvm_i32m1(vup, __riscv_vneg_v_i32m1(vup, vlmax), mneg_u, vlmax);
            vint32m1_t vd_abs = __riscv_vmerge_vvm_i32m1(vdown, __riscv_vneg_v_i32m1(vdown, vlmax), mneg_d, vlmax);
            vint32m1_t vl_abs = __riscv_vmerge_vvm_i32m1(vleft, __riscv_vneg_v_i32m1(vleft, vlmax), mneg_l, vlmax);
            vint32m1_t vr_abs = __riscv_vmerge_vvm_i32m1(vright, __riscv_vneg_v_i32m1(vright, vlmax), mneg_r, vlmax);

            vc_abs = __riscv_vsub_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vcenter, int_min, vlmax), vc_abs, 1, vlmax);
            vu_abs = __riscv_vsub_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vup, int_min, vlmax), vu_abs, 1, vlmax);
            vd_abs = __riscv_vsub_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vdown, int_min, vlmax), vd_abs, 1, vlmax);
            vl_abs = __riscv_vsub_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vleft, int_min, vlmax), vl_abs, 1, vlmax);
            vr_abs = __riscv_vsub_vx_i32m1_m(__riscv_vmseq_vx_i32m1_b32(vright, int_min, vlmax), vr_abs, 1, vlmax);

            vint32m1_t vsum4 = __riscv_vadd_vv_i32m1(vu_abs, vd_abs, vlmax);
            vsum4 = __riscv_vadd_vv_i32m1(vsum4, vl_abs, vlmax);
            vsum4 = __riscv_vadd_vv_i32m1(vsum4, vr_abs, vlmax);
            vint32m1_t vavg = __riscv_vsra_vx_i32m1(vsum4, 2, vlmax);

            vint32m1_t va = __riscv_vadd_vx_i32m1(vc_abs, 1, vlmax);
            vint32m1_t vb = __riscv_vadd_vx_i32m1(vavg, 1, vlmax);

            while (1) {
                vbool32_t mneq = __riscv_vmsne_vv_i32m1_b32(va, vb, vlmax);
                if (__riscv_vfirst_m_b32(mneq, vlmax) < 0) {
                    break;
                }

                vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(va, vb, vlmax);
                vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(va, vb, vlmax);

                vint32m1_t va0 = va;
                va = __riscv_vsub_vv_i32m1_m(mgt, va, vb, vlmax);
                vb = __riscv_vsub_vv_i32m1_m(mlt, vb, va0, vlmax);
            }

            __riscv_vse32_v_i32m1(dst + row_base + c, va, vlmax);

            vint64m2_t va64 = __riscv_vwadd_vx_i64m2(va, 0, vlmax);
            vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, va64, vlmax);
        }

        for (; c < inner_end; ++c) {
            const int idx = row_base + c;
            int center = src[idx];
            if (center < 0) center = (center == int_min) ? int_max : -center;

            int up = src[idx - stride];
            int down = src[idx + stride];
            int left = src[idx - 1];
            int right = src[idx + 1];

            if (up < 0) up = (up == int_min) ? int_max : -up;
            if (down < 0) down = (down == int_min) ? int_max : -down;
            if (left < 0) left = (left == int_min) ? int_max : -left;
            if (right < 0) right = (right == int_min) ? int_max : -right;

            const int neighbor_avg = (up + down + left + right) / 4;
            int a = center + 1;
            int b = neighbor_avg + 1;
            while (a != b) {
                if (a > b) {
                    a -= b;
                } else {
                    b -= a;
                }
            }
            dst[idx] = a;
            tail_sum += (long long)a;
        }

        if (cols > 1) {
            const int idx1 = row_base + (cols - 1);
            int center = src[idx1];
            if (center < 0) {
                center = (center == int_min) ? int_max : -center;
            }
            dst[idx1] = center;
            tail_sum += (long long)center;
        }
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vinit, vlmax);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, vred, 1);
    const long long checksum = (long long)tmp[0] + tail_sum;

    if (checksum > 2147483647LL) return 2147483647;
    if (checksum < -2147483647LL - 1LL) return -2147483647 - 1;
    return (int)checksum;
}
