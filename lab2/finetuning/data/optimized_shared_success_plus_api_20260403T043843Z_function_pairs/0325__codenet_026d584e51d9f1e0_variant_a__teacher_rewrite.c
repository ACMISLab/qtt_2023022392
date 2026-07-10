/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0325
 * Dataset record id: teacher::codenet_026d584e51d9f1e0_variant_a::grounded_direct_v1
 * sample_id: codenet_026d584e51d9f1e0_variant_a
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
int sieve_strided_conditional_reduce(int n, int stride, unsigned char *pn, int *arr) {
    if (n <= 0 || stride <= 0 || pn == 0 || arr == 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        pn[i] = 1;
    }
    if (n > 0) {
        pn[0] = 0;
    }
    if (n > 1) {
        pn[1] = 0;
    }

    for (int i = 2; i <= n / i; ++i) {
        if (pn[i]) {
            for (int j = i * i; j < n; j += i) {
                pn[j] = 0;
            }
        }
    }

    int total = 0;
    for (int i = 2; i < n; ++i) {
        int *cell = arr + i * stride;
        if (pn[i]) {
            int updated = *cell + (i & 3);
            *cell = updated;
            total += updated;
        } else if ((i % 3) == 0) {
            int updated = *cell - (i & 1);
            *cell = updated;
            total -= updated;
        } else {
            total += *cell;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_strided_conditional_reduce(int n, int stride, unsigned char *pn, int *arr)
{
    if (n <= 0 || stride <= 0 || pn == 0 || arr == 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        pn[i] = 1;
    }
    if (n > 0) {
        pn[0] = 0;
    }
    if (n > 1) {
        pn[1] = 0;
    }

    for (int i = 2; i <= n / i; ++i) {
        if (pn[i]) {
            for (int j = i * i; j < n; j += i) {
                pn[j] = 0;
            }
        }
    }

    int total = 0;
    for (int i = 2; i < n; ++i) {
        int *cell = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        if (pn[i]) {
            *cell = *cell + (i & 3);
        } else if ((i % 3) == 0) {
            *cell = *cell - (i & 1);
        }
    }

    const int count = n - 2;
    if (count > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        vint32m1_t vacc = vzero;
        for (int base = 0; base < count; base += (int)vlmax) {
            const size_t remaining = (size_t)(count - base);
            const vbool32_t m_act =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
            const int i0 = base + 2;

            vuint8mf4_t vpn = __riscv_vle8_v_u8mf4_m(m_act, pn + i0, vlmax);
            vbool32_t m_prime = __riscv_vmsne_vx_u8mf4_b32(vpn, 0, vlmax);
            m_prime = __riscv_vmand_mm_b32(m_act, m_prime, vlmax);

            vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i0, vlmax);
            vuint32m1_t vmod3 = __riscv_vremu_vx_u32m1(vidx_u, 3u, vlmax);
            vbool32_t m_mod3 = __riscv_vmseq_vx_u32m1_b32(vmod3, 0u, vlmax);
            m_mod3 = __riscv_vmand_mm_b32(m_act, m_mod3, vlmax);

            vbool32_t m_notprime = __riscv_vmnot_m_b32(m_prime, vlmax);
            vbool32_t m_mod3_notprime = __riscv_vmand_mm_b32(m_mod3, m_notprime, vlmax);

            const int32_t *cell_base =
                (const int32_t *)arr + (ptrdiff_t)i0 * (ptrdiff_t)stride;
            vint32m1_t vvals = __riscv_vlse32_v_i32m1_m(m_act, cell_base, byte_stride, vlmax);

            vint32m1_t vneg = __riscv_vneg_v_i32m1(vvals, vlmax);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vvals, vneg, m_mod3_notprime, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(m_act, vacc, vcontrib, vlmax);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        total = (int)sum;
    }

    return total;
}
