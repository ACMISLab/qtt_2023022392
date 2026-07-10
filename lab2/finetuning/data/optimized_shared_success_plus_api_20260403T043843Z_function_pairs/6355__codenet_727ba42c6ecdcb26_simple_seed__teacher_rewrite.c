/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6355
 * Dataset record id: teacher::codenet_727ba42c6ecdcb26_simple_seed::skeleton_first_v1
 * sample_id: codenet_727ba42c6ecdcb26_simple_seed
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
long long solve(long long a, long long d, int n, const int *is_prime_flags, long long *visited, int max_steps) {
    long long next = a;
    int cnt = 0;
    int idx = 0;
    while (cnt < n && idx < max_steps) {
        int hit = is_prime_flags[idx];
        cnt += (hit != 0);
        visited[idx] = next;
        next += d;
        idx++;
    }
    return next - d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long solve(long long a, long long d, int n, const int *is_prime_flags, long long *visited, int max_steps)
{
    long long next = a;
    int cnt = 0;
    int idx = 0;

    while (cnt < n && idx < max_steps) {
        size_t remaining = (size_t)(max_steps - idx);
        size_t vl = __riscv_vsetvl_e64m1(remaining);

        (void)__riscv_vsetvl_e32m1(vl);
        vint32m1_t vflag = __riscv_vle32_v_i32m1((const int32_t *)(is_prime_flags + idx), vl);
        vbool32_t mhit = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
        int hits = (int)__riscv_vcpop_m_b32(mhit, vl);

        if (cnt + hits < n) {
            (void)__riscv_vsetvl_e64m1(vl);

            vuint64m1_t vj = __riscv_vid_v_u64m1(vl);
            vuint64m1_t vstep = __riscv_vmul_vx_u64m1(vj, (uint64_t)d, vl);
            vuint64m1_t vval = __riscv_vadd_vx_u64m1(vstep, (uint64_t)next, vl);
            __riscv_vse64_v_u64m1((uint64_t *)(visited + idx), vval, vl);

            next += d * (long long)vl;
            cnt += hits;
            idx += (int)vl;
        } else {
            while (cnt < n && idx < max_steps) {
                cnt += (is_prime_flags[idx] != 0);
                visited[idx] = next;
                next += d;
                idx++;
            }
            break;
        }
    }

    return next - d;
}
