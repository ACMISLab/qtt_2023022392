/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6731
 * Dataset record id: teacher::codenet_36f3171fe7e15f01_variant_a::grounded_direct_v1
 * sample_id: codenet_36f3171fe7e15f01_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int count_strided_rising_triplets(const int *data, int n, int stride, int min_sum)
{
    if (data == 0 || n < 3 || stride <= 0) {
        return 0;
    }

    int result = 0;
    for (int i = 0; i < n; ++i) {
        int first = data[i];
        const int *p2 = data + i + stride;
        while (p2 < data + n) {
            int second = *p2;
            if (second > first) {
                const int *p3 = p2 + stride;
                while (p3 < data + n) {
                    int third = *p3;
                    if (third > second) {
                        long long sum = (long long)first + second + third;
                        if (sum >= (long long)min_sum) {
                            result += 1;
                        }
                    }
                    p3 += stride;
                }
            }
            p2 += stride;
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_rising_triplets(const int *data, int n, int stride, int min_sum)
{
    if (data == 0 || n < 3 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    int result = 0;

    for (int i = 0; i < n; ++i) {
        int first = data[i];

        for (int j = i + stride; j < n; j += stride) {
            int second = data[j];
            if (second <= first) {
                continue;
            }

            int start = j + stride;
            if (start >= n) {
                continue;
            }

            long long thr_ll = (long long)min_sum - (long long)first - (long long)second;

            if (thr_ll > 2147483647LL) {
                continue;
            }

            int count3 = ((n - 1 - start) / stride) + 1;
            size_t vl0 = __riscv_vsetvl_e32m1((size_t)count3);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);
            const vint32m1_t vzero0 = __riscv_vmv_v_x_i32m1(0, vl0);

            int done = 0;
            if (thr_ll <= (-2147483647LL - 1LL)) {
                while (done < count3) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count3 - done));
                    const int32_t *p3 =
                        (const int32_t *)(data + start + done * stride);
                    vint32m1_t vthird =
                        __riscv_vlse32_v_i32m1(p3, byte_stride, vl);

                    vbool32_t m_ok =
                        __riscv_vmsgt_vx_i32m1_b32(vthird, (int32_t)second, vl);
                    vint32m1_t vflag =
                        __riscv_vmerge_vxm_i32m1(vzero0, 1, m_ok, vl);
                    vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vflag, vl);

                    done += (int)vl;
                }
            } else {
                int32_t thr_minus1 = (int32_t)(thr_ll - 1LL);
                while (done < count3) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count3 - done));
                    const int32_t *p3 =
                        (const int32_t *)(data + start + done * stride);
                    vint32m1_t vthird =
                        __riscv_vlse32_v_i32m1(p3, byte_stride, vl);

                    vbool32_t m_gt_second =
                        __riscv_vmsgt_vx_i32m1_b32(vthird, (int32_t)second, vl);
                    vbool32_t m_ge_thr =
                        __riscv_vmsgt_vx_i32m1_b32(vthird, thr_minus1, vl);
                    vbool32_t m_ok =
                        __riscv_vmand_mm_b32(m_gt_second, m_ge_thr, vl);

                    vint32m1_t vflag =
                        __riscv_vmerge_vxm_i32m1(vzero0, 1, m_ok, vl);
                    vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vflag, vl);

                    done += (int)vl;
                }
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero0, vl0);
            result += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    return result;
}
