/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4798
 * Dataset record id: teacher::codenet_bb0c0dbc88608d23_variant_b::grounded_direct_v1
 * sample_id: codenet_bb0c0dbc88608d23_variant_b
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
long long block_neighbor_gcd_sum(const int *mat, int rows, int cols, int stride, int block_h, int block_w) {
    long long total = 0;
    if (!mat || rows <= 1 || cols <= 1 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int br = 0;
    while (br < rows - 1) {
        int bc = 0;
        while (bc < cols - 1) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows - 1) r_end = rows - 1;
            if (c_end > cols - 1) c_end = cols - 1;

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * stride + c;
                    int neighbors[2];
                    neighbors[0] = mat[idx + 1];
                    neighbors[1] = mat[idx + stride];

                    int k = 0;
                    while (k < 2) {
                        long long a = (long long)mat[idx];
                        long long b = (long long)neighbors[k];

                        if (a < 0) a = -a;
                        if (b < 0) b = -b;

                        if (a == 0) {
                            total += b;
                        } else if (b == 0) {
                            total += a;
                        } else {
                            while (a != 0) {
                                long long tmp = a;
                                a = b % a;
                                b = tmp;
                            }
                            total += b;
                        }
                        k++;
                    }
                    c++;
                }
                r++;
            }
            bc += block_w;
        }
        br += block_h;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long block_neighbor_gcd_sum(const int *mat, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!mat || rows <= 1 || cols <= 1 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)(cols - 1));
    vint64m2_t acc_total = __riscv_vmv_v_x_i64m2(0, vlmax);

    int br = 0;
    while (br < rows - 1) {
        int bc = 0;
        while (bc < cols - 1) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows - 1) r_end = rows - 1;
            if (c_end > cols - 1) c_end = cols - 1;

            int r = br;
            while (r < r_end) {
                const int32_t *row_ptr = (const int32_t *)(mat + (long long)r * stride);
                const int32_t *next_row_ptr = row_ptr + stride;

                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    vint32m1_t va32 = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vint32m1_t vr32 = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                    vint32m1_t vd32 = __riscv_vle32_v_i32m1(next_row_ptr + c, vl);

                    vint64m2_t va64 = __riscv_vsext_vf2_i64m2(va32, vl);
                    vint64m2_t vr64 = __riscv_vsext_vf2_i64m2(vr32, vl);
                    vint64m2_t vd64 = __riscv_vsext_vf2_i64m2(vd32, vl);

                    vbool32_t m_neg;
                    vint64m2_t vneg;

                    m_neg = __riscv_vmslt_vx_i64m2_b32(va64, 0, vl);
                    vneg = __riscv_vneg_v_i64m2(va64, vl);
                    vint64m2_t a = __riscv_vmerge_vvm_i64m2(va64, vneg, m_neg, vl);

                    m_neg = __riscv_vmslt_vx_i64m2_b32(vr64, 0, vl);
                    vneg = __riscv_vneg_v_i64m2(vr64, vl);
                    vint64m2_t b_right = __riscv_vmerge_vvm_i64m2(vr64, vneg, m_neg, vl);

                    m_neg = __riscv_vmslt_vx_i64m2_b32(vd64, 0, vl);
                    vneg = __riscv_vneg_v_i64m2(vd64, vl);
                    vint64m2_t b_down = __riscv_vmerge_vvm_i64m2(vd64, vneg, m_neg, vl);

                    vint64m2_t vone = __riscv_vmv_v_x_i64m2(1, vl);

                    vint64m2_t ar = a;
                    vint64m2_t brv = b_right;
                    vbool32_t active = __riscv_vmsne_vx_i64m2_b32(ar, 0, vl);
                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        vint64m2_t denom = __riscv_vmerge_vvm_i64m2(vone, ar, active, vl);
                        vint64m2_t rem = __riscv_vrem_vv_i64m2(brv, denom, vl);
                        vint64m2_t tmpa = ar;
                        ar = __riscv_vmerge_vvm_i64m2(ar, rem, active, vl);
                        brv = __riscv_vmerge_vvm_i64m2(brv, tmpa, active, vl);
                        active = __riscv_vmsne_vx_i64m2_b32(ar, 0, vl);
                    }
                    vint64m2_t gcd_right = brv;

                    vint64m2_t ad = a;
                    vint64m2_t bdv = b_down;
                    active = __riscv_vmsne_vx_i64m2_b32(ad, 0, vl);
                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        vint64m2_t denom = __riscv_vmerge_vvm_i64m2(vone, ad, active, vl);
                        vint64m2_t rem = __riscv_vrem_vv_i64m2(bdv, denom, vl);
                        vint64m2_t tmpa = ad;
                        ad = __riscv_vmerge_vvm_i64m2(ad, rem, active, vl);
                        bdv = __riscv_vmerge_vvm_i64m2(bdv, tmpa, active, vl);
                        active = __riscv_vmsne_vx_i64m2_b32(ad, 0, vl);
                    }
                    vint64m2_t gcd_down = bdv;

                    vint64m2_t sum = __riscv_vadd_vv_i64m2(gcd_right, gcd_down, vl);
                    acc_total = __riscv_vadd_vv_i64m2(acc_total, sum, vl);

                    c += (int)vl;
                }
                r++;
            }
            bc += block_w;
        }
        br += block_h;
    }

    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(acc_total, vacc0, vlmax);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, vsum, vl1);
    return (long long)tmp[0];
}
