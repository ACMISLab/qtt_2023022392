/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4529
 * Dataset record id: teacher::codenet_aefbcd1ad63ef1b4_simple_seed::grounded_direct_v1
 * sample_id: codenet_aefbcd1ad63ef1b4_simple_seed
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
int collect_primes_from_flags(const int *f, int maxn, int *prime) {
    int cnt = 0;
    for (int i = 2; i < maxn; ++i) {
        if (!f[i]) {
            prime[cnt] = i;
            cnt += 1;
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes_from_flags(const int *f, int maxn, int *prime)
{
    int cnt = 0;
    for (int i = 2; i < maxn; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(maxn - i));

        vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(f + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vf, 0, vl);
        size_t pop = __riscv_vcpop_m_b32(m, vl);

        if (pop) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(vid);

            vint32m1_t packed = __riscv_vcompress_vm_i32m1(idx, m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prime + cnt), packed, pop);
            cnt += (int)pop;
        }

        i += (int)vl;
    }

    return cnt;
}
