/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6609
 * Dataset record id: teacher::codenet_00cee110a61bc0d5_variant_b::grounded_direct_v1
 * sample_id: codenet_00cee110a61bc0d5_variant_b
 * split: val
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
int block_pair_gcd_accumulate(const int *matrix, int rows, int cols, int stride, int *gcd_map, int map_stride) {
    int r = 0;
    int total = 0;
    while (r + 1 < rows) {
        int c = 0;
        while (c + 1 < cols) {
            int a = matrix[r * stride + c];
            int b = matrix[r * stride + (c + 1)];
            int d = matrix[(r + 1) * stride + c];
            int e = matrix[(r + 1) * stride + (c + 1)];

            int n = a + e;
            int m = b + d;
            if (n < 0) n = -n;
            if (m < 0) m = -m;

            if (n == 0) {
                n = m;
            } else if (m != 0) {
                while (n % m != 0) {
                    int rem = n % m;
                    n = m;
                    m = rem;
                }
                n = m;
            }

            gcd_map[(r / 2) * map_stride + (c / 2)] = n;
            total += n;
            c += 2;
        }
        r += 2;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_pair_gcd_accumulate(const int *matrix, int rows, int cols, int stride, int *gcd_map, int map_stride)
{
    int total = 0;
    const int pair_count = cols / 2;
    const int row_pair_count = rows / 2;
    const ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));

    if (pair_count <= 0 || row_pair_count <= 0) {
        return 0;
    }

    for (int rp = 0; rp < row_pair_count; ++rp) {
        const int r = rp * 2;
        const int *row0 = matrix + r * stride;
        const int *row1 = matrix + (r + 1) * stride;
        int *out_row = gcd_map + rp * map_stride;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)pair_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int p = 0; p < pair_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - p));

            vint32m1_t va = __riscv_vlse32_v_i32m1(row0 + p * 2, byte_stride, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(row0 + p * 2 + 1, byte_stride, vl);
            vint32m1_t vd = __riscv_vlse32_v_i32m1(row1 + p * 2, byte_stride, vl);
            vint32m1_t ve = __riscv_vlse32_v_i32m1(row1 + p * 2 + 1, byte_stride, vl);

            vint32m1_t n = __riscv_vadd_vv_i32m1(va, ve, vl);
            vint32m1_t m = __riscv_vadd_vv_i32m1(vb, vd, vl);

            // abs via (x ^ (x >> 31)) - (x >> 31)
            vint32m1_t nsign = __riscv_vsra_vx_i32m1(n, 31, vl);
            n = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(n, nsign, vl), nsign, vl);
            vint32m1_t msign = __riscv_vsra_vx_i32m1(m, 31, vl);
            m = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(m, msign, vl), msign, vl);

            vuint32m1_t nu = __riscv_vreinterpret_v_i32m1_u32m1(n);
            vuint32m1_t mu = __riscv_vreinterpret_v_i32m1_u32m1(m);

            // Default for lanes where nu==0 or mu==0: gcd(nu,mu) = nu+mu.
            vuint32m1_t resu = __riscv_vadd_vv_u32m1(nu, mu, vl);

            vbool32_t n_nonzero = __riscv_vmsne_vx_u32m1_b32(nu, 0u, vl);
            vbool32_t m_nonzero = __riscv_vmsne_vx_u32m1_b32(mu, 0u, vl);
            vbool32_t active = __riscv_vmand_mm_b32(n_nonzero, m_nonzero, vl);

            if (__riscv_vcpop_m_b32(active, vl) != 0) {
                vuint32m1_t factor = __riscv_vmv_v_x_u32m1(1u, vl);

                // Remove common factors of 2.
                for (;;) {
                    vuint32m1_t nm_or = __riscv_vor_vv_u32m1(nu, mu, vl);
                    vbool32_t even = __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(nm_or, 1u, vl), 0u, vl);
                    vbool32_t common = __riscv_vmand_mm_b32(even, active, vl);
                    if (__riscv_vcpop_m_b32(common, vl) == 0)
                        break;

                    vuint32m1_t nu_s = __riscv_vsrl_vx_u32m1(nu, 1u, vl);
                    vuint32m1_t mu_s = __riscv_vsrl_vx_u32m1(mu, 1u, vl);
                    nu = __riscv_vmerge_vvm_u32m1(nu, nu_s, common, vl);
                    mu = __riscv_vmerge_vvm_u32m1(mu, mu_s, common, vl);

                    vuint32m1_t f2 = __riscv_vmul_vx_u32m1(factor, 2u, vl);
                    factor = __riscv_vmerge_vvm_u32m1(factor, f2, common, vl);
                }

                // Make nu odd.
                for (;;) {
                    vbool32_t n_even = __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(nu, 1u, vl), 0u, vl);
                    vbool32_t to_shift = __riscv_vmand_mm_b32(n_even, active, vl);
                    if (__riscv_vcpop_m_b32(to_shift, vl) == 0)
                        break;
                    vuint32m1_t nu_s = __riscv_vsrl_vx_u32m1(nu, 1u, vl);
                    nu = __riscv_vmerge_vvm_u32m1(nu, nu_s, to_shift, vl);
                }

                // Stein's algorithm.
                for (;;) {
                    vbool32_t m_nz = __riscv_vmsne_vx_u32m1_b32(mu, 0u, vl);
                    vbool32_t iter = __riscv_vmand_mm_b32(active, m_nz, vl);
                    if (__riscv_vcpop_m_b32(iter, vl) == 0)
                        break;

                    // Make mu odd (while mu even and mu != 0).
                    for (;;) {
                        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(mu, 1u, vl), 0u, vl);
                        vbool32_t shiftm = __riscv_vmand_mm_b32(iter, m_even, vl);
                        if (__riscv_vcpop_m_b32(shiftm, vl) == 0)
                            break;
                        vuint32m1_t mu_s = __riscv_vsrl_vx_u32m1(mu, 1u, vl);
                        mu = __riscv_vmerge_vvm_u32m1(mu, mu_s, shiftm, vl);
                    }

                    vuint32m1_t nmin = __riscv_vminu_vv_u32m1(nu, mu, vl);
                    vuint32m1_t nmax = __riscv_vmaxu_vv_u32m1(nu, mu, vl);

                    nu = __riscv_vmerge_vvm_u32m1(nu, nmin, iter, vl);
                    mu = __riscv_vmerge_vvm_u32m1(mu, nmax, iter, vl);

                    vuint32m1_t mu_sub = __riscv_vsub_vv_u32m1(mu, nu, vl);
                    mu = __riscv_vmerge_vvm_u32m1(mu, mu_sub, iter, vl);
                }

                vuint32m1_t g = __riscv_vmul_vv_u32m1(nu, factor, vl);
                resu = __riscv_vmerge_vvm_u32m1(resu, g, active, vl);
            }

            vint32m1_t res = __riscv_vreinterpret_v_u32m1_i32m1(resu);
            __riscv_vse32_v_i32m1(out_row + p, res, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, res, vl);

            p += (int)vl;
        }

        int acc_buf[vlmax];
        __riscv_vse32_v_i32m1(acc_buf, vacc, vlmax);
        for (size_t i = 0; i < vlmax; ++i)
            total += acc_buf[i];
    }

    return total;
}
