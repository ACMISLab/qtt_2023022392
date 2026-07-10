/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6132
 * Dataset record id: teacher::codenet_80c89535a28b628b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_80c89535a28b628b_simple_seed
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
int simple_seed(const char *str, int n, const char s[4]) {
    int res = 0;
    int many = 1;

    for (int i = 0; i < n; ++i) {
        if (str[i] >= '0' && str[i] <= '9') {
            many *= (str[i] - '0');
        } else {
            for (int j = 0; j < 4; ++j) {
                if (str[i] == s[j]) {
                    for (int k = 0; k < j; ++k) {
                        many *= 10;
                    }
                    res += many;
                    many = 1;
                    break;
                }
            }
        }
    }

    return res + many;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *str, int n, const char s[4])
{
    int res = 0;
    int many = 1;

    enum { CHUNK = 256 };
    uint8_t tag_buf[CHUNK];

    // tag 约定：
    //   0..9   -> digit value
    //   10..13 -> symbol s[0..3]
    //   255    -> 其他字符（忽略）
    const int unit_mul[4] = {1, 10, 100, 1000};

    int i = 0;
    while (i < n) {
        int avl = n - i;
        if (avl > CHUNK) avl = CHUNK;

        size_t vl = __riscv_vsetvl_e8m1((size_t)avl);

        vuint8m1_t vch = __riscv_vle8_v_u8m1((const uint8_t *)(str + i), vl);

        // 默认全部标成 255（无效/忽略）
        vuint8m1_t vtag = __riscv_vmv_v_x_u8m1((uint8_t)255, vl);

        // 先匹配 4 个符号，写成 10..13
        for (int j = 0; j < 4; ++j) {
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)s[j], vl);
            vuint8m1_t vcode = __riscv_vmv_v_x_u8m1((uint8_t)(10 + j), vl);
            vtag = __riscv_vmerge_vvm_u8m1(vtag, vcode, m, vl);
        }

        // 再匹配数字，让“数字优先”覆盖掉可能重名的 s[j]
        // vdig = ch - '0'
        vuint8m1_t vdig = __riscv_vsub_vx_u8m1(vch, (uint8_t)'0', vl);

        // 对 unsigned 而言：
        // '0'..'9' -> 0..9
        // 其他字符 -> >9（或下溢成很大值）
        vbool8_t is_digit = __riscv_vmsleu_vx_u8m1_b8(vdig, 9, vl);

        vtag = __riscv_vmerge_vvm_u8m1(vtag, vdig, is_digit, vl);

        __riscv_vse8_v_u8m1(tag_buf, vtag, vl);

        // 保持原顺序做标量归并，语义不变
        for (size_t k = 0; k < vl; ++k) {
            uint8_t tag = tag_buf[k];

            if (tag <= 9) {
                many *= (int)tag;
            } else if (tag <= 13) {
                int j = (int)(tag - 10);
                res += many * unit_mul[j];
                many = 1;
            } else {
                // 与原代码一致：非数字且不匹配 s[0..3] 时忽略
            }
        }

        i += (int)vl;
    }

    return res + many;
}
