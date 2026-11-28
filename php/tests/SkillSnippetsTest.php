<?php

declare(strict_types=1);

namespace HopTop\Fit\Tests;

use PHPUnit\Framework\TestCase;

/**
 * Runs the agent-skill snippets and compares their output with the
 * `.expected` file beside each.
 */
final class SkillSnippetsTest extends TestCase
{
    public function testQuickstartMatchesExpected(): void
    {
        $dir = dirname(__DIR__) . '/skills/hop-top-fit-php/assets/snippets/quickstart';

        ob_start();
        try {
            require $dir . '/quickstart.php';
        } finally {
            $got = (string) ob_get_clean();
        }

        $this->assertSame(file_get_contents($dir . '/quickstart.expected'), $got);
    }
}
