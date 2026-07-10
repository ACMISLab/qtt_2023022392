/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4590
 * Dataset record id: teacher::codenet_b19a694cefaf2f39_variant_a::grounded_direct_v1
 * sample_id: codenet_b19a694cefaf2f39_variant_a
 * split: train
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
long long count_quadruple_agreements_strided(const int *data, int n, int stride, int target, int *anchor_score) {
    long long agreement_count = 0;
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (anchor_score != 0) {
        for (int i = 0; i < n; ++i) {
            anchor_score[i] = 0;
        }
    }

    for (int a = 0; a < n; ++a) {
        int va = data[a * stride];
        for (int b = a + 1; b < n; ++b) {
            int vab = va + data[b * stride];
            for (int c = b + 1; c < n; ++c) {
                int vabc = vab + data[c * stride];
                for (int d = c + 1; d < n; ++d) {
                    int sum = vabc + data[d * stride];
                    if (sum == target) {
                        ++agreement_count;
                        if (anchor_score != 0) {
                            anchor_score[a] += 1;
                        }
                    } else if (anchor_score != 0 && sum < target) {
                        anchor_score[a] += (target - sum == 1);
                    }
                }
            }
        }
    }

    return agreement_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_quadruple_agreements_strided(const int *data, int n, int stride, int target, int *anchor_score)
{
    long long agreement_count = 0;
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (anchor_score != 0) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(anchor_score + i, v0, vl);
            i += (int)vl;
        }
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vlmax);
    const vuint32m1_t vone_u = __riscv_vmv_v_x_u32m1(1u, vlmax);

    for (int a = 0; a < n; ++a) {
        const int va = data[(size_t)a * (size_t)stride];
        long long anchor_acc = 0;
        for (int b = a + 1; b < n; ++b) {
            const int vab = va + data[(size_t)b * (size_t)stride];
            for (int c = b + 1; c < n; ++c) {
                const int vabc = vab + data[(size_t)c * (size_t)stride];
                int d = c + 1;

                vuint32m1_t acc_eq = vzero_u;
                vuint32m1_t acc_near = vzero_u;

                while (d < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - d));
                    const int *pd = data + (size_t)d * (size_t)stride;

                    vint32m1_t vd = (stride == 1) ? __riscv_vle32_v_i32m1(pd, vl)
                                                  : __riscv_vlse32_v_i32m1(pd, byte_stride, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vd, vabc, vl);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vuint32m1_t inc_eq = __riscv_vmerge_vvm_u32m1(vzero_u, vone_u, meq, vl);
                    acc_eq = __riscv_vadd_vv_u32m1_tu(acc_eq, acc_eq, inc_eq, vl);

                    if (anchor_score != 0) {
                        vbool32_t mnear = __riscv_vmseq_vx_i32m1_b32(vsum, target - 1, vl);
                        vuint32m1_t inc_near = __riscv_vmerge_vvm_u32m1(vzero_u, vone_u, mnear, vl);
                        acc_near = __riscv_vadd_vv_u32m1_tu(acc_near, acc_near, inc_near, vl);
                    }

                    d += (int)vl;
                }

                const vuint32m1_t eq_red = __riscv_vredsum_vs_u32m1_u32m1(acc_eq, vzero_u, vlmax);
                const uint32_t eq_count = __riscv_vmv_x_s_u32m1_u32(eq_red);
                agreement_count += (long long)eq_count;

                if (anchor_score != 0) {
                    const vuint32m1_t near_red = __riscv_vredsum_vs_u32m1_u32m1(acc_near, vzero_u, vlmax);
                    const uint32_t near_count = __riscv_vmv_x_s_u32m1_u32(near_red);
                    anchor_acc += (long long)(eq_count + near_count);
                }
            }
        }

        if (anchor_score != 0) {
            anchor_score[a] = (int)anchor_acc;
        }
    }

    return agreement_count;
}
