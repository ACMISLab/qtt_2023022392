/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0881
 * Dataset record id: teacher::codenet_1783182dea2d7706_simple_seed::grounded_direct_v1
 * sample_id: codenet_1783182dea2d7706_simple_seed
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
long long split_equal_runs(const char *restrict s, long long n, long long *restrict begin, long long *restrict end)
{
    if (n <= 0) {
        return 0;
    }

    long long run_count = 0;
    begin[0] = 0;

    for (long long i = 0; i < n; ++i) {
        int is_boundary = (i == n - 1) || (s[i] != s[i + 1]);
        if (is_boundary) {
            end[run_count] = i + 1;
            ++run_count;
            if (i + 1 < n) {
                begin[run_count] = i + 1;
            }
        }
    }

    return run_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long split_equal_runs(const char *restrict s, long long n, long long *restrict begin, long long *restrict end)
{
    if (n <= 0) {
        return 0;
    }

    const unsigned char *p = (const unsigned char *)s;

    long long run_count = 0;
    begin[0] = 0;

    long long i = 0;
    while (i + 1 < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)((n - 1) - i));
        vuint8m1_t v0 = __riscv_vle8_v_u8m1(p + i, vl);
        vuint8m1_t v1 = __riscv_vle8_v_u8m1(p + i + 1, vl);
        vbool8_t m = __riscv_vmsne_vv_u8m1_b8(v0, v1, vl);

        size_t cnt = __riscv_vcpop_m_b8(m, vl);
        if (cnt) {
            vuint64m8_t vidx = __riscv_vid_v_u64m8(vl);
            vidx = __riscv_vadd_vx_u64m8(vidx, (uint64_t)(i + 1), vl);

            vuint64m8_t packed = __riscv_vcompress_vm_u64m8(vidx, m, vl);
            __riscv_vse64_v_u64m8((uint64_t *)(end + run_count), packed, cnt);
            __riscv_vse64_v_u64m8((uint64_t *)(begin + run_count + 1), packed, cnt);
            run_count += (long long)cnt;
        }

        i += (long long)vl;
    }

    end[run_count] = n;
    ++run_count;
    return run_count;
}
