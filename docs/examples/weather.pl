#!/usr/bin/perl
# A sample tool program for June that needs the internet: it tells the weather
# in a place. It runs without a network, like every tool of the person's own,
# and has June ask for it: `_meta` names the addresses, and `june/fetch` asks
# for one page. June asks the person before the first time.
#
#   perl weather.pl
#
# Open-Meteo answers without an account. `docs/tools-and-skills.md` says how to
# add the program.
use strict;
use warnings;
use utf8;
use JSON::PP;

my $json = JSON::PP->new->utf8->canonical;
$| = 1;

my $place = { type => 'string', description => 'A town, such as Lisbon', maxLength => 60 };
my @tools = (
    {   name        => 'weather_in',
        description => 'Tells the weather in a town, now and for the next three days.',
        inputSchema =>
            { type => 'object', properties => { place => $place }, required => ['place'] },
        annotations => { readOnlyHint => JSON::PP::true },
        _meta       =>
            { 'june/addresses' => [ 'geocoding-api.open-meteo.com', 'api.open-meteo.com' ] },
    },
);

my @sky = (
    [ 1,  'clear' ],
    [ 3,  'cloudy' ],
    [ 48, 'fog' ],
    [ 67, 'rain' ],
    [ 77, 'snow' ],
    [ 82, 'showers' ],
    [ 86, 'snow showers' ],
    [ 99, 'thunder' ],
);

sub sky {
    my $code = shift;
    my ($kind) = grep { $code <= $_->[0] } @sky;
    return $kind ? $kind->[1] : 'unknown';
}

# Has June fetch one page: she answers with its status and its text.
sub fetch {
    my $url = shift;
    my %asks = (id => 'page', method => 'june/fetch', params => { url => $url });
    print $json->encode({ jsonrpc => '2.0', %asks }), "\n";
    my $reply = $json->decode(scalar <STDIN>);
    die "$reply->{error}{message}\n" if $reply->{error};
    my $page = $reply->{result};
    die "The weather service answered $page->{status}\n" if $page->{status} != 200;
    return JSON::PP->new->decode($page->{body});
}

sub weather_in {
    my $name = shift->{place};
    utf8::encode(my $asked = $name);
    $asked =~ s/([^A-Za-z0-9_.~-])/sprintf '%%%02X', ord $1/ge;
    my $towns = fetch("https://geocoding-api.open-meteo.com/v1/search?count=1&name=$asked");
    my $town = $towns->{results}[0] or die "I know no place called $name\n";
    my $weather = fetch('https://api.open-meteo.com/v1/forecast?forecast_days=3&timezone=auto'
            . "&latitude=$town->{latitude}&longitude=$town->{longitude}"
            . '&current=temperature_2m,weather_code'
            . '&daily=weather_code,temperature_2m_min,temperature_2m_max');
    my ($now, $days) = @$weather{qw(current daily)};
    my @lines = sprintf '%s, %s: now %s, %s °C', $town->{name}, $town->{country} // '',
        sky($now->{weather_code}), $now->{temperature_2m};
    for my $day (0 .. $#{ $days->{time} }) {
        push @lines, sprintf '%s: %s, %s to %s °C', $days->{time}[$day],
            sky($days->{weather_code}[$day]),
            map { $days->{$_}[$day] } qw(temperature_2m_min temperature_2m_max);
    }
    return join "\n", @lines;
}

my %run = (weather_in => \&weather_in);

while (my $line = <STDIN>) {
    my $asked = $json->decode($line);
    next unless exists $asked->{id};
    my %reply = (jsonrpc => '2.0', id => $asked->{id});
    if ($asked->{method} eq 'tools/list') {
        $reply{result} = { tools => \@tools };
    }
    elsif ($asked->{method} eq 'tools/call' and my $tool = $run{ $asked->{params}{name} }) {
        my $said = eval { $tool->($asked->{params}{arguments}) };
        my $wrong = $said ? JSON::PP::false : JSON::PP::true;
        $reply{result}
            = { content => [ { type => 'text', text => $said || $@ } ], isError => $wrong };
    }
    else {
        $reply{error} = { code => -32601, message => 'I do not know this request' };
    }
    print $json->encode(\%reply), "\n";
}
