/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6924
 * Dataset record id: teacher::codenet_82a06909d9435520_simple_seed::grounded_direct_v1
 * sample_id: codenet_82a06909d9435520_simple_seed
 * split: val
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
int sieve_remove_step(int *vec, int len, int top) {
    int i = 0;
    int write = 0;
    while (i < len) {
        int e = vec[i];
        if (e % top != 0) {
            vec[write] = e;
            ++write;
        }
        ++i;
    }
    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_remove_step(int *vec, int len, int top)
{
    if (len <= 0) {
        return 0;
    }
    if (top == 1 || top == -1) {
        return 0;
    }

    int i = 0;
    int write = 0;

    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(vec + i), vl);

        vint32m1_t q = __riscv_vdiv_vx_i32m1(v, top, vl);
        vint32m1_t prod = __riscv_vmul_vx_i32m1(q, top, vl);
        vint32m1_t rem = __riscv_vsub_vv_i32m1(v, prod, vl);

        vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(rem, 0, vl);
        size_t kept = __riscv_vcpop_m_b32(keep, vl);

        if (kept) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, keep, vl);
            size_t out_vl = __riscv_vsetvl_e32m1(kept);
            __riscv_vse32_v_i32m1((int32_t *)(vec + write), packed, out_vl);
            write += (int)kept;
        }

        i += (int)vl;
    }

    return write;
}
