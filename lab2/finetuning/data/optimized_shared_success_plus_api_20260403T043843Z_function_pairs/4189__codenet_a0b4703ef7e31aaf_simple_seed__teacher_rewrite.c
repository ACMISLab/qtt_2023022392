/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4189
 * Dataset record id: teacher::codenet_a0b4703ef7e31aaf_simple_seed::grounded_direct_v1
 * sample_id: codenet_a0b4703ef7e31aaf_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void mark_primes(const int *arr, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int x = arr[i];
        int is_prime = (x >= 2);
        if (x != 2) {
            is_prime = is_prime && ((x & 1) != 0);
            for (int d = 3; d <= x / d; d += 2) {
                is_prime = is_prime && (x % d != 0);
            }
        }
        out[i] = is_prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes(const int *arr, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int *p = arr + i;
        int max_x = 0;
        for (size_t j = 0; j < vl; ++j) {
            int x = p[j];
            if (x > max_x) {
                max_x = x;
            }
        }

        int d_max = 1;
        while ((long long)(d_max + 1) * (d_max + 1) <= (long long)max_x) {
            ++d_max;
        }

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)p, vl);

        vbool32_t lt2 = __riscv_vmslt_vx_i32m1_b32(vx, 2, vl);
        vbool32_t prime = __riscv_vmnot_m_b32(lt2, vl);

        vbool32_t is_two = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);

        vbool32_t two_or_odd = __riscv_vmor_mm_b32(is_two, odd, vl);
        prime = __riscv_vmand_mm_b32(prime, two_or_odd, vl);

        vbool32_t not_two = __riscv_vmnot_m_b32(is_two, vl);
        vbool32_t check = __riscv_vmand_mm_b32(prime, not_two, vl);

        for (int d = 3; d <= d_max; d += 2) {
            int dd = d * d;

            vbool32_t lt_dd = __riscv_vmslt_vx_i32m1_b32(vx, dd, vl);
            vbool32_t ge_dd = __riscv_vmnot_m_b32(lt_dd, vl);
            vbool32_t active = __riscv_vmand_mm_b32(check, ge_dd, vl);

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t divisible = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t comp = __riscv_vmand_mm_b32(active, divisible, vl);
            vbool32_t not_comp = __riscv_vmnot_m_b32(comp, vl);

            prime = __riscv_vmand_mm_b32(prime, not_comp, vl);
            check = __riscv_vmand_mm_b32(check, not_comp, vl);
            check = __riscv_vmand_mm_b32(check, ge_dd, vl);
        }

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 1, prime, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}
