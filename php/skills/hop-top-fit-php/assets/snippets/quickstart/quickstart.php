<?php

declare(strict_types=1);

use HopTop\Fit\AdapterInterface;
use HopTop\Fit\Advice;
use HopTop\Fit\AdvisorInterface;
use HopTop\Fit\CompositeScorer;
use HopTop\Fit\Session;

// Run from a project that has fit installed:
//   php -d auto_prepend_file=vendor/autoload.php quickstart.php

$advisor = new class implements AdvisorInterface {
    public function generateAdvice(array $context): Advice
    {
        return new Advice('tax', 'Cite sources.', 0.8);
    }

    public function modelId(): string
    {
        return 'static';
    }
};

$adapter = new class implements AdapterInterface {
    public function call(string $prompt, Advice $advice): array
    {
        return ["echo: {$prompt}", ['model' => 'echo']];
    }
};

$session = new Session($advisor, $adapter, CompositeScorer::fromDimensions(['accuracy']));
[$output, $reward, $trace] = $session->run('hello');

printf("output=%s score=%.1f domain=%s\n", $output, $reward->score, $trace->advice->domain);
