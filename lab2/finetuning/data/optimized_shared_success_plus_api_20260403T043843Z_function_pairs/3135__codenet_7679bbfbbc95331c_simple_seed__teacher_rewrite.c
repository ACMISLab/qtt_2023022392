/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3135
 * Dataset record id: teacher::codenet_7679bbfbbc95331c_simple_seed::grounded_direct_v1
 * sample_id: codenet_7679bbfbbc95331c_simple_seed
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
int isprime_with_list(long long n, const int *divisors, int count){
    int ok = (n >= 2);
    for (int i = 0; i < count; ++i) {
        int d = divisors[i];
        int hit = (d > 1) && (n % d == 0);
        ok = ok & (1 - hit);
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isprime_with_list(long long n, const int *divisors, int count)
{
    int ok = (n >= 2);
    if (!ok || count <= 0)
        return ok;

    unsigned long vlmax = __riscv_vsetvl_e64m1((unsigned long)count);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vbool64_t mhit_acc = __riscv_vmsne(vzero, (long long)0, vlmax);

    int i = 0;
    while (i < count) {
        unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)(count - i));

        vint32mf2_t vdiv32 = __riscv_vle32_v_i32mf2((const int32_t *)(divisors + i), vl);
        vint64m1_t vdiv64 = __riscv_vsext_vf2(vdiv32, vl);

        vbool64_t md_gt1 = __riscv_vmsgt(vdiv64, (long long)1, vl);
        vint64m1_t vdiv_safe = __riscv_vmax(vdiv64, (long long)2, vl);

        vint64m1_t vn = __riscv_vmv_v_x_i64m1((long long)n, vl);
        vint64m1_t vrem = __riscv_vrem(vn, vdiv_safe, vl);

        vbool64_t mrem0 = __riscv_vmseq(vrem, (long long)0, vl);
        vbool64_t mhit = __riscv_vmand(md_gt1, mrem0, vl);

        mhit_acc = __riscv_vmor(mhit_acc, mhit, vl);

        i += (int)vl;
    }

    if (__riscv_vfirst(mhit_acc, vlmax) >= 0)
        ok = 0;

    return ok;
}
