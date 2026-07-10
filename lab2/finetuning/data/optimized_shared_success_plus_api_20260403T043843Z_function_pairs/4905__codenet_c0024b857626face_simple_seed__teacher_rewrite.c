/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4905
 * Dataset record id: teacher::codenet_c0024b857626face_simple_seed::grounded_direct_v1
 * sample_id: codenet_c0024b857626face_simple_seed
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
int simple_seed_append_and_filter(const int *restrict vec,
                                  int vec_len_after_erase,
                                  int *restrict primes,
                                  int primes_len,
                                  int max_value) {
    int n = primes_len;
    for (int i = 0; i < vec_len_after_erase; ++i) {
        primes[n + i] = vec[i];
    }
    n += vec_len_after_erase;

    int write = 0;
    for (int i = 0; i < n; ++i) {
        int v = primes[i];
        int keep = (v <= max_value);
        primes[write] = v;
        write += keep;
    }
    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_append_and_filter(const int *restrict vec, int vec_len_after_erase, int *restrict primes, int primes_len, int max_value)
{
    int n = primes_len;

    if (vec_len_after_erase > 0) {
        for (int i = 0; i < vec_len_after_erase; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_len_after_erase - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(vec + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(primes + n + i), v, vl);
            i += (int)vl;
        }
    }
    n += vec_len_after_erase;

    int write = 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(primes + i), vl);
        vbool32_t keep = __riscv_vmsle_vx_i32m1_b32(v, max_value, vl);
        vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(v, keep, vl);
        size_t kept = __riscv_vcpop_m_b32(keep, vl);

        if (kept) {
            __riscv_vse32_v_i32m1((int32_t *)(primes + write), vcomp, kept);
            write += (int)kept;
        }

        i += (int)vl;
    }

    return write;
}
