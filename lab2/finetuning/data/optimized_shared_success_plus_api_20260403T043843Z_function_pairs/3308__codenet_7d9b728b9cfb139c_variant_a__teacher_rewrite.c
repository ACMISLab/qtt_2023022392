/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3308
 * Dataset record id: teacher::codenet_7d9b728b9cfb139c_variant_a::grounded_direct_v1
 * sample_id: codenet_7d9b728b9cfb139c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_strided_after_pivot_runs(const int *a, int n, int pivot, int stride)
{
    if (a == (const int *)0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    int acc = 0;

    while (i < n) {
        int v = *(a + i);

        if (v == pivot) {
            int run_len = 0;
            while (i < n && *(a + i) == pivot) {
                run_len++;
                i += stride;
            }
            if (i < n) {
                int next = *(a + i);
                if (next > pivot) {
                    acc += next * run_len;
                } else {
                    acc -= (pivot - next) * run_len;
                }
            }
        } else {
            if ((v % 2) == 0) {
                acc += v;
            } else {
                acc -= v;
            }
            i += stride;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_after_pivot_runs(const int *a, int n, int pivot, int stride)
{
    if (a == (const int *)0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int acc = 0;
    int run_len = 0;
    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;

    int k = 0;
    while (k + (int)vl <= count) {
        const int32_t *base = (const int32_t *)(a + (ptrdiff_t)k * (ptrdiff_t)stride);
        const vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        const vbool32_t m_pivot = __riscv_vmseq_vx_i32m1_b32(vs, pivot, vl);

        if (__riscv_vcpop_m_b32(m_pivot, vl) == 0) {
            if (run_len > 0) {
                int v0 = a[(ptrdiff_t)k * (ptrdiff_t)stride];
                if (v0 > pivot) {
                    acc += v0 * run_len;
                } else {
                    acc -= (pivot - v0) * run_len;
                }
                run_len = 0;
            }

            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vs, 1, vl), 0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vs, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vs, vneg, m_odd, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

            k += (int)vl;
            continue;
        }

        int v = a[(ptrdiff_t)k * (ptrdiff_t)stride];
        if (v == pivot) {
            run_len++;
        } else {
            if (run_len > 0) {
                if (v > pivot) {
                    acc += v * run_len;
                } else {
                    acc -= (pivot - v) * run_len;
                }
                run_len = 0;
            }

            if ((v & 1) == 0) {
                acc += v;
            } else {
                acc -= v;
            }
        }
        k += 1;
    }

    for (; k < count; ++k) {
        int v = a[(ptrdiff_t)k * (ptrdiff_t)stride];
        if (v == pivot) {
            run_len++;
        } else {
            if (run_len > 0) {
                if (v > pivot) {
                    acc += v * run_len;
                } else {
                    acc -= (pivot - v) * run_len;
                }
                run_len = 0;
            }

            if ((v & 1) == 0) {
                acc += v;
            } else {
                acc -= v;
            }
        }
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    acc += __riscv_vmv_x_s_i32m1_i32(vsum);

    return acc;
}
