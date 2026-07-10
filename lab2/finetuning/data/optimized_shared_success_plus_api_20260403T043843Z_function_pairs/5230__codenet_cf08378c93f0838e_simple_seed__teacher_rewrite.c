/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5230
 * Dataset record id: teacher::codenet_cf08378c93f0838e_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf08378c93f0838e_simple_seed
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
void rengeSwap(int b,int e,int* ans){
    b--;
    if(b<=0||e<=0){
        return;
    }
    int n=b+e;
    for(int i=0;i<b/2;i++){
        int t=ans[i];
        ans[i]=ans[b-1-i];
        ans[b-1-i]=t;
    }
    for(int i=0;i<e/2;i++){
        int t=ans[b+i];
        ans[b+i]=ans[n-1-i];
        ans[n-1-i]=t;
    }
    for(int i=0;i<n/2;i++){
        int t=ans[i];
        ans[i]=ans[n-1-i];
        ans[n-1-i]=t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rengeSwap(int b, int e, int* ans)
{
    b--;
    if (b <= 0 || e <= 0) {
        return;
    }

    int *base = ans;
    int a_len = b;
    int b_len = e;

    while (a_len != b_len) {
        int *p1;
        int *p2;
        int len;

        if (a_len < b_len) {
            p1 = base;
            p2 = base + a_len;
            len = a_len;
        } else {
            p1 = base + (a_len - b_len);
            p2 = base + a_len;
            len = b_len;
        }

        for (int off = 0; off < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(p1 + off), vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(p2 + off), vl);
            __riscv_vse32_v_i32m1((int32_t *)(p1 + off), v2, vl);
            __riscv_vse32_v_i32m1((int32_t *)(p2 + off), v1, vl);
            off += (int)vl;
        }

        if (a_len < b_len) {
            base += a_len;
            b_len -= a_len;
        } else {
            a_len -= b_len;
        }
    }

    {
        int *p1 = base;
        int *p2 = base + a_len;
        for (int off = 0; off < a_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(a_len - off));
            vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(p1 + off), vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(p2 + off), vl);
            __riscv_vse32_v_i32m1((int32_t *)(p1 + off), v2, vl);
            __riscv_vse32_v_i32m1((int32_t *)(p2 + off), v1, vl);
            off += (int)vl;
        }
    }
}
