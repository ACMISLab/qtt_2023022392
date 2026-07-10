/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5496
 * Dataset record id: teacher::codenet_da75eadae49f93d0_variant_b::grounded_direct_v1
 * sample_id: codenet_da75eadae49f93d0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int transform_matrix_with_gcd_neighborhood(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    int checksum = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int x = r + 1;
            int y = c + 1;
            int probe = (x < y) ? x : y;
            int gcd = 1;

            while (probe > 0) {
                if ((x % probe == 0) && (y % probe == 0)) {
                    gcd = probe;
                    break;
                }
                probe--;
            }

            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            int v = src[rr * cols + cc];
                            if (rr == r && cc == c) {
                                sum += v * gcd;
                            } else {
                                sum += v;
                            }
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r * cols + c] = sum;
            checksum += (sum ^ (r + c));
            c++;
        }
        r++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_matrix_with_gcd_neighborhood(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vchk_acc = vzero;

    int checksum_scalar = 0;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                const int remaining = (cols - 1) - c;
                const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                const int *row_up = src + (r - 1) * cols;
                const int *row_mid = src + r * cols;
                const int *row_dn = src + (r + 1) * cols;

                const vint32m1_t up_l = __riscv_vle32_v_i32m1(row_up + c - 1, vl);
                const vint32m1_t up_c = __riscv_vle32_v_i32m1(row_up + c, vl);
                const vint32m1_t up_r = __riscv_vle32_v_i32m1(row_up + c + 1, vl);

                const vint32m1_t mid_l = __riscv_vle32_v_i32m1(row_mid + c - 1, vl);
                const vint32m1_t mid_c = __riscv_vle32_v_i32m1(row_mid + c, vl);
                const vint32m1_t mid_r = __riscv_vle32_v_i32m1(row_mid + c + 1, vl);

                const vint32m1_t dn_l = __riscv_vle32_v_i32m1(row_dn + c - 1, vl);
                const vint32m1_t dn_c = __riscv_vle32_v_i32m1(row_dn + c, vl);
                const vint32m1_t dn_r = __riscv_vle32_v_i32m1(row_dn + c + 1, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, mid_c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_r, vl);

                vint32m1_t a = __riscv_vmv_v_x_i32m1(r + 1, vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vy_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(c + 1), vl);
                vint32m1_t b = __riscv_vreinterpret_v_u32m1_i32m1(vy_u);

                vbool32_t gcd_active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                while (__riscv_vcpop_m_b32(gcd_active, vl) != 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(gcd_active, a, b, vl);
                    a = __riscv_vmerge_vvm_i32m1(a, b, gcd_active, vl);
                    b = __riscv_vmerge_vvm_i32m1(b, rem, gcd_active, vl);
                    gcd_active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                }
                const vint32m1_t vgcd = a;

                const vint32m1_t g_minus1 = __riscv_vsub_vx_i32m1(vgcd, 1, vl);
                const vint32m1_t center_adj = __riscv_vmul_vv_i32m1(g_minus1, mid_c, vl);
                const vint32m1_t outv = __riscv_vadd_vv_i32m1(sum, center_adj, vl);

                __riscv_vse32_v_i32m1(dst + r * cols + c, outv, vl);

                vuint32m1_t vcc_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
                vint32m1_t vcc = __riscv_vreinterpret_v_u32m1_i32m1(vcc_u);
                vint32m1_t vrp = __riscv_vadd_vx_i32m1(vcc, r, vl);
                vint32m1_t vx = __riscv_vxor_vv_i32m1(outv, vrp, vl);
                vchk_acc = __riscv_vadd_vv_i32m1(vchk_acc, vx, vl);

                c += (int)vl;
            } else {
                int x = r + 1;
                int y = c + 1;
                int a = x;
                int b = y;
                while (b != 0) {
                    int t = a % b;
                    a = b;
                    b = t;
                }
                int gcd = a;

                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr >= 0 && rr < rows) {
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc >= 0 && cc < cols) {
                                int v = src[rr * cols + cc];
                                if (rr == r && cc == c) {
                                    sum += v * gcd;
                                } else {
                                    sum += v;
                                }
                            }
                        }
                    }
                }

                dst[r * cols + c] = sum;
                checksum_scalar += (sum ^ (r + c));
                ++c;
            }
        }
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t chk_red = __riscv_vredsum_vs_i32m1_i32m1(vchk_acc, vzero, vlmax);
    int checksum_vec = __riscv_vmv_x_s_i32m1_i32(chk_red);

    return checksum_scalar + checksum_vec;
}
