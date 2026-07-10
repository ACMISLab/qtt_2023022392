/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6272
 * Dataset record id: teacher::codenet_db5db32ec8d3ce6f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_db5db32ec8d3ce6f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed_sieve(int max_num, int top_prime, _Bool *restrict primes) {
    if (max_num < 2 || top_prime < 2 || top_prime > max_num) {
        return;
    }

    while (1) {
        for (int count = top_prime + top_prime; count <= max_num; count += top_prime) {
            primes[count] = 0;
        }

        int next_prime = top_prime;
        int found = 0;
        for (int i = top_prime + 1; i <= max_num; ++i) {
            int is_prime = primes[i] ? 1 : 0;
            int take = (1 - found) & is_prime;
            next_prime = take ? i : next_prime;
            found |= is_prime;
        }

        if (!found || next_prime > max_num / next_prime) {
            break;
        }
        top_prime = next_prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_sieve(int max_num, int top_prime, _Bool *restrict primes)
{
    if (max_num < 2 || top_prime < 2 || top_prime > max_num) {
        return;
    }

    while (1) {
        {
            uint8_t *p = (uint8_t *)primes;
            int step = top_prime;
            int limit = max_num / step;
            int nstores = limit - 1;
            if (nstores > 0) {
                uint8_t *base = p + (size_t)(2 * step);
                ptrdiff_t stride = (ptrdiff_t)step;
                int done = 0;
                while (done < nstores) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)(nstores - done));
                    vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1(base + (size_t)done * (size_t)step, stride, z, vl);
                    done += (int)vl;
                }
            }
        }

        int next_prime = top_prime;
        int found = 0;

        const uint8_t *p = (const uint8_t *)primes;
        int i = top_prime + 1;
        while (i <= max_num) {
            size_t remaining = (size_t)(max_num - i + 1);
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
            vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
            vbool8_t m_nz = __riscv_vmnot_m_b8(m_zero, vl);
            long pos = __riscv_vfirst_m_b8(m_nz, vl);
            if (pos >= 0) {
                next_prime = i + (int)pos;
                found = 1;
                break;
            }
            i += (int)vl;
        }

        if (!found || next_prime > max_num / next_prime) {
            break;
        }
        top_prime = next_prime;
    }
}
