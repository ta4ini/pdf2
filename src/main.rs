use anyhow::{Context, Result};
use oar_ocr::prelude::*;
use pdfium_render::prelude::*;

fn main() -> Result<()> {
    // 1. Инициализируем PDFium (ищем libpdfium.so / pdfium.dll рядом с бинарником или в системе)
    let pdfium = Pdfium::new(
        Pdfium::bind_to_library(Pdfium::pdfium_platform_library_name_at_path("./"))
            .or_else(|_| Pdfium::bind_to_system_library())
            .context("Не удалось загрузить библиотеку PDFium")?,
    );

    // 2. Инициализируем пайплайн анализа структуры документов (PP-StructureV3)
    // Включает: PP-DocLayoutV3, классификатор таблиц, SLANeXt (проводные),
    // SLANet+ (беспроводные), детектор ячеек RT-DETR и OCR.
    let structure = OARStructureBuilder::pp_structurev3()
        .with_ocr(
            "./models/pp-ocrv5_mobile_det.onnx",
            "./models/cyrillic_pp-ocrv5_mobile_rec.onnx",
            "./models/ppocrv5_cyrillic_dict.txt", // check for double .txt in your filename
        )
        .build()
        .context("Ошибка инициализации OARStructureBuilder")?;

    // Настройки рендеринга для сканов: 2000px по ширине (~200-250 DPI для А4) —
    // оптимальный баланс скорости и точности распознавания мелких цифр в таблицах.
    let render_config = PdfRenderConfig::new()
        .set_target_width(2000)
        .set_maximum_height(3000);

    let document = pdfium.load_pdf_from_file("./tablicy_na_russkom.pdf", None)?;
    //let document = pdfium.load_pdf_from_file("./sample_image_tables.pdf", None)?;

    for (page_idx, page) in document.pages().iter().enumerate() {
        println!("=== Страница {} ===", page_idx + 1);

        // Проверяем наличие текстового слоя
        let raw_text = page.text()?.all();
        let meaningful_chars = raw_text.chars().filter(|c| !c.is_whitespace()).count();

        // if meaningful_chars > 50 {
        //     // Векторный PDF: здесь можно забирать координаты символов через
        //     // page.text()?.chars() для быстрой сборки сетки без нейросетей.
        //     println!("Обнаружен текстовый слой ({} символов).", meaningful_chars);

        //     // При желании даже векторный PDF со сложными объединёнными ячейками
        //     // можно прогнать через structure, если геометрический парсинг не справляется.
        // } else {
        // Скан или картинка: рендерим страницу в буфер в памяти
        println!("Текстовый слой отсутствует. Запуск OCR и распознавания таблиц...");

        let rgb_image = page
            .render_with_config(&render_config)?
            .as_image()? // Получаем image::DynamicImage
            .into_rgb8();

        // Передаём изображение напрямую в пайплайн oar-ocr
        let results = structure.predict(&[rgb_image])?;

        if let Some(result) = results.first() {
            // Весь документ (включая таблицы) в Markdown:
            println!("{}", result.to_markdown());

            // Или весь документ в HTML (таблицы будут в виде тегов <table>...</table>):
            println!("{}", result.to_html());

            // for table in &result.tables {
            //     println!(
            //         "Найдена таблица ({:?}), bbox: {:?}",
            //         table.table_type, table.bbox
            //     );

            //     for cell in &table.cells {
            //         // У каждой ячейки есть текст, координаты bbox и индексы строк/столбцов (row/col)
            //         println!("{:?}", cell);
            //     }
            // }

            for (table_idx, table) in result.tables.iter().enumerate() {
                println!("=== Таблица {} ===", table_idx + 1);
                let cells = extract_expanded_cells(table);

                for item in &cells {
                    println!(
                        "[row: {}, col: {}] -> {}",
                        item.rowid, item.colid, item.text
                    );
                }
            }
        }

        // // Выводим распознанный документ (таблицы форматируются в Markdown/HTML)
        // println!("{}", result.to_markdown());

        // // При необходимости можно пройтись по найденным таблицам отдельно:
        // for table in &result.tables {
        //     println!("Найдена таблица ({:?}), bbox: {:?}", table.table_type, table.bbox);
        //     if let Some(html) = &table.html {
        //         println!("HTML-структура:\n{}", html);
        //     }
        // }
        // }
    }

    Ok(())
}

#[derive(Debug, Clone)]
struct CellRecord {
    pub rowid: usize,
    pub colid: usize,
    pub text: String,
}

fn extract_expanded_cells(table: &oar_ocr::domain::structure::TableResult) -> Vec<CellRecord> {
    let mut records = Vec::new();

    for cell in &table.cells {
        let text = cell.text.as_deref().unwrap_or("").trim().to_string();
        let start_row = cell.row.unwrap_or(0);
        let start_col = cell.col.unwrap_or(0);
        let r_span = cell.row_span.unwrap_or(1).max(1);
        let c_span = cell.col_span.unwrap_or(1).max(1);

        for r in start_row..(start_row + r_span) {
            for c in start_col..(start_col + c_span) {
                records.push(CellRecord {
                    rowid: r,
                    colid: c,
                    text: text.clone(),
                });
            }
        }
    }

    records.sort_by_key(|c| (c.rowid, c.colid));
    records
}
