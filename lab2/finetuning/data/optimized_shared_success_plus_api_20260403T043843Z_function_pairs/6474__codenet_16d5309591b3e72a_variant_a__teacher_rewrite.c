/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6474
 * Dataset record id: teacher::codenet_16d5309591b3e72a_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_16d5309591b3e72a_variant_a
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
int score_strided_prime_residuals(const int *prime_table, int prime_count,
                                  const int *data, int count, int stride,
                                  int *residual_out) {
    if (prime_table == 0 || data == 0 || residual_out == 0 ||
        prime_count <= 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < count; ++i) {
        int x = data[i * stride];
        int v = (x > 1) ? x : 1;
        int removed = 0;

        for (int j = 0; j < prime_count; ++j) {
            int p = prime_table[j];
            if (p < 2) {
                continue;
            }
            if (p > v / p) {
                break;
            }
            while (v % p == 0) {
                v /= p;
                ++removed;
            }
        }

        residual_out[i] = (x > 1) ? v : x;

        if (x > 1 && removed == 0) {
            total += x;
        } else if (removed > 0 && (removed & 1)) {
            total += residual_out[i];
        } else {
            total -= residual_out[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_prime_residuals(const int *prime_table, int prime_count, const int *data, int count, int stride, int *residual_out)
{
    if (prime_table == 0 || data == 0 || residual_out == 0 ||
        prime_count <= 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t remaining = (size_t)(count - i);
        size_t vl = (remaining >= vlmax) ? vlmax : __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * stride), byte_stride, vl);

        vbool32_t mxgt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vv = __riscv_vmerge_vvm_i32m1(vone, vx, mxgt1, vl);
        vint32m1_t vremoved = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t mask_alive = mxgt1;

        for (int j = 0; j < prime_count; ++j) {
            int p = prime_table[j];
            if (p < 2) {
                continue;
            }
            long long p2ll = (long long)p * (long long)p;
            if (p2ll > 2147483647LL) {
                break;
            }
            int p2 = (int)p2ll;

            vbool32_t mvge = __riscv_vmsge_vx_i32m1_b32(vv, p2, vl);
            mask_alive = __riscv_vmand_mm_b32(mask_alive, mvge, vl);
            if (__riscv_vcpop_m_b32(mask_alive, vl) == 0) {
                break;
            }

            for (;;) {
                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vv, p, vl);
                vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                mdiv = __riscv_vmand_mm_b32(mdiv, mask_alive, vl);
                if (__riscv_vcpop_m_b32(mdiv, vl) == 0) {
                    break;
                }

                vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vv, p, vl);
                vv = __riscv_vmerge_vvm_i32m1(vv, vdiv, mdiv, vl);

                vint32m1_t vrinc = __riscv_vadd_vx_i32m1(vremoved, 1, vl);
                vremoved = __riscv_vmerge_vvm_i32m1(vremoved, vrinc, mdiv, vl);
            }
        }

        vint32m1_t vresidual = __riscv_vmerge_vvm_i32m1(vx, vv, mxgt1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(residual_out + i), vresidual, vl);

        vint32m1_t vcont = __riscv_vneg_v_i32m1(vresidual, vl);

        vbool32_t mremoved_gt0 = __riscv_vmsgt_vx_i32m1_b32(vremoved, 0, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vremoved, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
        vbool32_t mpos_res = __riscv_vmand_mm_b32(mremoved_gt0, modd, vl);
        vcont = __riscv_vmerge_vvm_i32m1(vcont, vresidual, mpos_res, vl);

        vbool32_t mremoved0 = __riscv_vmseq_vx_i32m1_b32(vremoved, 0, vl);
        vbool32_t maddx = __riscv_vmand_mm_b32(mxgt1, mremoved0, vl);
        vcont = __riscv_vmerge_vvm_i32m1(vcont, vx, maddx, vl);

        vtotal = __riscv_vadd_vv_i32m1(vtotal, vcont, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    int total = __riscv_vmv_x_s_i32m1_i32(vred);
    return total;
}
