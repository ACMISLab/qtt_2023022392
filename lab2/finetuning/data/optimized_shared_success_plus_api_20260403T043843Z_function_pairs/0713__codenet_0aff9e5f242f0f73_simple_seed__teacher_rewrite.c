/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0713
 * Dataset record id: teacher::codenet_0aff9e5f242f0f73_simple_seed::grounded_direct_v1
 * sample_id: codenet_0aff9e5f242f0f73_simple_seed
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
int find(const int *is_prime_flag, int a, int d, int n){
    int count = 0;
    for(;;){
        if(is_prime_flag[a]) ++count;
        if(count == n) return a;
        a += d;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find(const int *is_prime_flag, int a, int d, int n)
{
    int count = 0;

    if (d == 1 && n > 0) {
        const int32_t *p = (const int32_t *)(is_prime_flag + a);
        int remaining = n;
        for (;;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)256);

            vint32m1_t vflags = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vflags, 0, vl);

            size_t block_cnt = __riscv_vcpop_m_b32(m, vl);
            if ((int)block_cnt < remaining) {
                remaining -= (int)block_cnt;
                p += vl;
                a += (int)vl;
                continue;
            }

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            int k = remaining;
            for (;;) {
                long first = __riscv_vfirst_m_b32(m, vl);
                if (--k == 0) {
                    return a + (int)first;
                }
                vbool32_t after = __riscv_vmsgtu_vx_u32m1_b32(vid, (uint32_t)first, vl);
                m = __riscv_vmand_mm_b32(m, after, vl);
            }
        }
    }

    for (;;) {
        if (is_prime_flag[a]) ++count;
        if (count == n) return a;
        a += d;
    }
}
