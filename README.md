# infra-学习日记

学习笔记按年份、月份和日期自动整理。点击年份，再选月份，就能看到当月所有文章。点击某个日期可以连着阅读当天的全部正文，点击文章标题可以单独阅读或分享这一篇。

## 第一次发布

1. 解压下载的 ZIP，打开能直接看到 `index.html`、`_config.yml` 和 `_posts` 的文件夹。
2. 登录 GitHub，[创建公开仓库](https://github.com/new?name=infra-xuexi-riji&visibility=public)。网址使用 `infra-xuexi-riji`，网页上显示的标题是「infra-学习日记」。
3. 创建仓库后，点 **uploading an existing file**。在解压的文件夹里按 **Ctrl + A**，把选中的全部文件和子文件夹一起拖入网页，点 **Commit changes** 保存。回到仓库首页时，应能直接看到 `index.html`。
4. 打开仓库的 **Settings → Pages**。在 **Source** 选 **Deploy from a branch**，分支选 **main**，目录选 **/ (root)**，点 **Save**。
5. 等 **Visit site** 出现后点击它，即可打开、收藏或分享博客。

## 写下一篇日记

1. 打开仓库的 **Code → _posts → Add file → Create new file**。
2. 文件名写成 `年-月-日-主题.md`。例如 `2026-12-08-kv-cache.md`。年写四位，月和日各写两位。同一天写多篇时，为每篇换一个主题名。
3. 复制下面的内容，把标题和正文换成自己的。文件最上面的两行 `---` 用来标出文章信息的起止位置，请保留。

```markdown
---
title: "KV Cache 学习笔记"
---

## 今天弄懂的问题

在这里写下你的记录。
```

4. 点 **Commit changes**。等 Pages 发布完成，这篇文章就会自动出现在对应的年、月、日。跨月和跨年时也只需新建文章。

## 修改已有文章

在 `_posts` 里点开文章，再点右上角的铅笔图标。编辑完后点 **Commit changes**。仓库中两篇标有“示例”的文章沿用了你原博客的面试笔记和学习日记模板，可以直接编辑。
