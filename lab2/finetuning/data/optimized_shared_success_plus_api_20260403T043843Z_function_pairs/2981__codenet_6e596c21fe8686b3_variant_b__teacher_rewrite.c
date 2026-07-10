/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2981
 * Dataset record id: teacher::codenet_6e596c21fe8686b3_variant_b::grounded_direct_v1
 * sample_id: codenet_6e596c21fe8686b3_variant_b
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
int accumulate_neighbor_gcd(const int *grid, int rows, int cols, int in_stride, int *out, int out_stride) {
    int r = 0;
    int changed = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int center = grid[r * in_stride + c];
            int sum_gcd = 0;
            int dr = -1;

            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            int a = center;
                            int b = grid[rr * in_stride + cc];

                            if (a < 0) a = -a;
                            if (b < 0) b = -b;

                            while (b != 0) {
                                int rem = a % b;
                                a = b;
                                b = rem;
                            }

                            sum_gcd += a;
                        }
                        dc++;
                    }
                }
                dr++;
            }

            out[r * out_stride + c] = sum_gcd;
            if (sum_gcd != center) {
                changed++;
            }
            c++;
        }
        r++;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_neighbor_gcd(const int *grid, int rows, int cols, int in_stride, int *out, int out_stride)
{
    int changed = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vchanged = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        const int *row_in = grid + r * in_stride;
        int *row_out = out + r * out_stride;

        if (rows <= 2 || cols <= 2 || r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int center = row_in[c];
                int sum_gcd = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) continue;
                    const int *nbr_row = grid + rr * in_stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) continue;
                        int a = center;
                        int b = nbr_row[cc];
                        if (a < 0) a = -a;
                        if (b < 0) b = -b;
                        while (b != 0) {
                            int rem = a % b;
                            a = b;
                            b = rem;
                        }
                        sum_gcd += a;
                    }
                }
                row_out[c] = sum_gcd;
                if (sum_gcd != center) ++changed;
            }
            continue;
        }

        {
            int c = 0;
            int center = row_in[c];
            int sum_gcd = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                const int *nbr_row = grid + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    int a = center;
                    int b = nbr_row[cc];
                    if (a < 0) a = -a;
                    if (b < 0) b = -b;
                    while (b != 0) {
                        int rem = a % b;
                        a = b;
                        b = rem;
                    }
                    sum_gcd += a;
                }
            }
            row_out[c] = sum_gcd;
            if (sum_gcd != center) ++changed;
        }

        const int *row_m1 = grid + (r - 1) * in_stride;
        const int *row_0 = row_in;
        const int *row_p1 = grid + (r + 1) * in_stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            const vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t vcenter_abs = vcenter;
            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcenter_abs, 0, vl);
                vcenter_abs =
                    __riscv_vmerge_vvm_i32m1(vcenter_abs, __riscv_vneg_v_i32m1(vcenter_abs, vl), mneg, vl);
            }

            vint32m1_t v_m1_m1 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t v_m1_0 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v_m1_p1 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
            vint32m1_t v_0_m1 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t v_0_p1 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
            vint32m1_t v_p1_m1 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t v_p1_0 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v_p1_p1 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v_m1_m1, 0, vl);
                v_m1_m1 = __riscv_vmerge_vvm_i32m1(v_m1_m1, __riscv_vneg_v_i32m1(v_m1_m1, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(v_m1_0, 0, vl);
                v_m1_0 = __riscv_vmerge_vvm_i32m1(v_m1_0, __riscv_vneg_v_i32m1(v_m1_0, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(v_m1_p1, 0, vl);
                v_m1_p1 = __riscv_vmerge_vvm_i32m1(v_m1_p1, __riscv_vneg_v_i32m1(v_m1_p1, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(v_0_m1, 0, vl);
                v_0_m1 = __riscv_vmerge_vvm_i32m1(v_0_m1, __riscv_vneg_v_i32m1(v_0_m1, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(v_0_p1, 0, vl);
                v_0_p1 = __riscv_vmerge_vvm_i32m1(v_0_p1, __riscv_vneg_v_i32m1(v_0_p1, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(v_p1_m1, 0, vl);
                v_p1_m1 = __riscv_vmerge_vvm_i32m1(v_p1_m1, __riscv_vneg_v_i32m1(v_p1_m1, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(v_p1_0, 0, vl);
                v_p1_0 = __riscv_vmerge_vvm_i32m1(v_p1_0, __riscv_vneg_v_i32m1(v_p1_0, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(v_p1_p1, 0, vl);
                v_p1_p1 = __riscv_vmerge_vvm_i32m1(v_p1_p1, __riscv_vneg_v_i32m1(v_p1_p1, vl), mneg, vl);
            }

            vint32m1_t vsum = vzero;
            for (int t = 0; t < 9; ++t) {
                vint32m1_t vb;
                switch (t) {
                    case 0: vb = v_m1_m1; break;
                    case 1: vb = v_m1_0; break;
                    case 2: vb = v_m1_p1; break;
                    case 3: vb = v_0_m1; break;
                    case 4: vb = vcenter_abs; break;
                    case 5: vb = v_0_p1; break;
                    case 6: vb = v_p1_m1; break;
                    case 7: vb = v_p1_0; break;
                    default: vb = v_p1_p1; break;
                }

                vint32m1_t a = vcenter_abs;
                vint32m1_t b = vb;
                while (1) {
                    vbool32_t bnz = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    if (__riscv_vcpop_m_b32(bnz, vl) == 0) {
                        break;
                    }

                    vbool32_t bz = __riscv_vmseq_vx_i32m1_b32(b, 0, vl);
                    vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(b, vone, bz, vl);
                    vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);

                    a = __riscv_vmerge_vvm_i32m1(a, b, bnz, vl);
                    b = __riscv_vmerge_vvm_i32m1(b, rem, bnz, vl);
                }
                vsum = __riscv_vadd_vv_i32m1(vsum, a, vl);
            }

            __riscv_vse32_v_i32m1(row_out + c, vsum, vl);

            vbool32_t mchg = __riscv_vmsne_vv_i32m1_b32(vsum, vcenter, vl);
            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, mchg, vl);
            vchanged = __riscv_vadd_vv_i32m1(vchanged, vinc, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int center = row_in[c_last];
            int sum_gcd = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                const int *nbr_row = grid + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols) continue;
                    int a = center;
                    int b = nbr_row[cc];
                    if (a < 0) a = -a;
                    if (b < 0) b = -b;
                    while (b != 0) {
                        int rem = a % b;
                        a = b;
                        b = rem;
                    }
                    sum_gcd += a;
                }
            }
            row_out[c_last] = sum_gcd;
            if (sum_gcd != center) ++changed;
        }
    }

    {
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vchanged, vzero, vlmax);
        int32_t inc = 0;
        __riscv_vse32_v_i32m1(&inc, vred, 1);
        changed += (int)inc;
    }

    return changed;
}
