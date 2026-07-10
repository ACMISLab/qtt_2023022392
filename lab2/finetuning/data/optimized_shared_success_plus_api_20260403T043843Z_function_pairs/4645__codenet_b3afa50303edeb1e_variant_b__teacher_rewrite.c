/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4645
 * Dataset record id: teacher::codenet_b3afa50303edeb1e_variant_b::grounded_direct_v1
 * sample_id: codenet_b3afa50303edeb1e_variant_b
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
int matrix_prime_neighborhood_pass(const int *src, int *dst, int rows, int cols, int stride, int n)
{
    int primes[] = {2, 3, 5, 7, 11, 13, 17, -1};
    int d, s = 0;
    int br = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || n <= 1) {
        return -1;
    }

    d = n - 1;
    while (d > 0 && (d & 1) == 0) {
        ++s;
        d >>= 1;
    }

    while (br < rows) {
        int bc = 0;
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        while (bc < cols) {
            int c_end = bc + 2;
            int r = br;
            if (c_end > cols) c_end = cols;

            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int up = (r > 0) ? (r - 1) : r;
                    int down = (r + 1 < rows) ? (r + 1) : r;
                    int left = (c > 0) ? (c - 1) : c;
                    int right = (c + 1 < cols) ? (c + 1) : c;
                    long long center = src[r * stride + c];
                    long long cross = src[up * stride + c] + src[down * stride + c]
                                    + src[r * stride + left] + src[r * stride + right];
                    long long acc = 0;
                    int i = 0;

                    while (primes[i] != -1 && primes[i] < n) {
                        int p = primes[i];
                        acc += center * (p + s + 1) + cross * (((p ^ d) & 3) + 1);
                        ++i;
                    }

                    dst[r * stride + c] = (int)(acc / (s + 1));
                    ++c;
                }
                ++r;
            }
            bc += 2;
        }
        br += 2;
    }

    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_prime_neighborhood_pass(const int *src, int *dst, int rows, int cols, int stride, int n)
{
    int primes[] = {2, 3, 5, 7, 11, 13, 17, -1};
    int d, s = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || n <= 1) {
        return -1;
    }

    d = n - 1;
    while (d > 0 && (d & 1) == 0) {
        ++s;
        d >>= 1;
    }

    long long coef_center = 0;
    long long coef_cross = 0;
    for (int i = 0; primes[i] != -1 && primes[i] < n; ++i) {
        int p = primes[i];
        coef_center += (long long)(p + s + 1);
        coef_cross += (long long)(((p ^ d) & 3) + 1);
    }

    int denom = s + 1;

    for (int r = 0; r < rows; ++r) {
        int up = (r > 0) ? (r - 1) : r;
        int down = (r + 1 < rows) ? (r + 1) : r;

        const int *row_ptr = src + r * stride;
        const int *up_ptr = src + up * stride;
        const int *down_ptr = src + down * stride;
        int *dst_ptr = dst + r * stride;

        if (cols == 1) {
            long long center = row_ptr[0];
            long long cross = (long long)up_ptr[0] + (long long)down_ptr[0] + center + center;
            long long acc = center * coef_center + cross * coef_cross;
            dst_ptr[0] = (int)(acc / denom);
            continue;
        }

        {
            int c = 0;
            int left = 0;
            int right = 1;
            long long center = row_ptr[c];
            long long cross = (long long)up_ptr[c] + (long long)down_ptr[c]
                            + (long long)row_ptr[left] + (long long)row_ptr[right];
            long long acc = center * coef_center + cross * coef_cross;
            dst_ptr[c] = (int)(acc / denom);
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + c, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(down_ptr + c, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);

            vint32m1_t vsum_ud = __riscv_vadd_vv_i32m1(vup, vdown, vl);
            vint32m1_t vsum_lr = __riscv_vadd_vv_i32m1(vleft, vright, vl);
            vint32m1_t vcross = __riscv_vadd_vv_i32m1(vsum_ud, vsum_lr, vl);

            vint64m2_t vcenter64 = __riscv_vwadd_vx_i64m2(vcenter, 0, vl);
            vint64m2_t vcross64 = __riscv_vwadd_vx_i64m2(vcross, 0, vl);

            vint64m2_t vacc64 = __riscv_vmul_vx_i64m2(vcenter64, coef_center, vl);
            vacc64 = __riscv_vadd_vv_i64m2(vacc64, __riscv_vmul_vx_i64m2(vcross64, coef_cross, vl), vl);
            vacc64 = __riscv_vdiv_vx_i64m2(vacc64, (long long)denom, vl);

            vint32m1_t vout = __riscv_vnsra_wx_i32m1(vacc64, 0, vl);
            __riscv_vse32_v_i32m1(dst_ptr + c, vout, vl);

            c += (int)vl;
        }

        {
            int c = cols - 1;
            int left = c - 1;
            int right = c;
            long long center = row_ptr[c];
            long long cross = (long long)up_ptr[c] + (long long)down_ptr[c]
                            + (long long)row_ptr[left] + (long long)row_ptr[right];
            long long acc = center * coef_center + cross * coef_cross;
            dst_ptr[c] = (int)(acc / denom);
        }
    }

    return s;
}
