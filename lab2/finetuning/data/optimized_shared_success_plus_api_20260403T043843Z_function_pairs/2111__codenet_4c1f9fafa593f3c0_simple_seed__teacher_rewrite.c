/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2111
 * Dataset record id: teacher::codenet_4c1f9fafa593f3c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_4c1f9fafa593f3c0_simple_seed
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
void eratos(int n, _Bool prime[]){
    for(int i=0;i<=n;i++) prime[i]=0;
    for(int i=3;i<=n;i+=2) prime[i]=1;
    if(n>=2) prime[2]=1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, _Bool prime[])
{
    if (n < 0) return;

    unsigned char *p = (unsigned char *)prime;
    int total = n + 1;

    int i = 0;
    for (; i < total && (((uintptr_t)(p + i)) & 3u); ++i) {
        p[i] = 0;
    }
    {
        int word_count = (total - i) >> 2;
        int widx = 0;
        int32_t *wbase = (int32_t *)(void *)(p + i);
        while (widx < word_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(word_count - widx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(wbase + widx, vz, vl);
            widx += (int)vl;
        }
        i += word_count << 2;
    }
    for (; i < total; ++i) {
        p[i] = 0;
    }

    if (n >= 3) {
        p[3] = 1;

        int j = 4;
        for (; j < total && (((uintptr_t)(p + j)) & 3u); ++j) {
            p[j] = (unsigned char)(j & 1);
        }
        {
            int word_count = (total - j) >> 2;
            int widx = 0;
            int32_t *wbase = (int32_t *)(void *)(p + j);
            int32_t pattern = (j & 1) ? (int32_t)0x00010001u : (int32_t)0x01000100u;
            while (widx < word_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(word_count - widx));
                vint32m1_t vp = __riscv_vmv_v_x_i32m1(pattern, vl);
                __riscv_vse32_v_i32m1(wbase + widx, vp, vl);
                widx += (int)vl;
            }
            j += word_count << 2;
        }
        for (; j < total; ++j) {
            p[j] = (unsigned char)(j & 1);
        }

    }

    if (n >= 2) {
        p[2] = 1;
    }
}
