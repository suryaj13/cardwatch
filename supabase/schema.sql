-- Usage counts for the site: how many people use it, how many come back, and where they came from.
-- One table, card_events. The page (cardwatch/web/index.html, the `usage` block) adds a row for a visit and for
-- each thing done. The site can add rows and nothing else: it cannot read, change or delete them.
-- Run this in the Supabase SQL editor (safe to run again after an update). The project's URL and publishable
-- key go in USAGE_DB at the top of the `usage` block.

create table if not exists public.card_events (
  id          bigint generated always as identity primary key,
  received_at timestamptz not null default now(),
  device      uuid not null,            -- a random id made in the browser; not an account
  visit       uuid not null,            -- one per page load
  app         text,                     -- the page's version; 'dev' rows are local tries and are left out of every view
  name        text not null,            -- visit | view | search | filter | card_view | collection_import | outbound_click | watch | export
  at          timestamptz,              -- the browser's clock; received_at is the one the views count by
  props       jsonb not null default '{}'
);
create index if not exists card_events_name on public.card_events (name, received_at);
create index if not exists card_events_device on public.card_events (device, received_at);

alter table public.card_events enable row level security;
revoke all on public.card_events from anon, authenticated;
grant insert on public.card_events to anon;
drop policy if exists "the site can add card events" on public.card_events;
create policy "the site can add card events" on public.card_events for insert to anon
  with check (
    name in ('visit', 'view', 'search', 'filter', 'card_view', 'collection_import', 'outbound_click', 'watch', 'export')
    and pg_column_size(props) < 2000
    and (app is null or length(app) <= 24)
  );

-- One row per browser. "actions" are things done on purpose (a search, a filter, an asset opened, a collection
-- graded, a link followed, a watchlist star, a download). Loading the page and switching section do not count.
create or replace view public.card_people with (security_invoker = true) as
  select device,
         min(received_at) as first_seen,
         max(received_at) as last_seen,
         count(distinct (received_at at time zone 'utc')::date) as days_seen,
         count(distinct visit) as visits,
         count(*) filter (where name not in ('visit', 'view')) as actions,
         count(*) filter (where name = 'card_view') as cards_opened,
         count(*) filter (where name = 'collection_import') as collections_graded,
         coalesce((array_agg(coalesce(props->>'source', props->>'referrer') order by id) filter (where name = 'visit'))[1], 'direct') as source
  from public.card_events
  where app is distinct from 'dev'
  group by device;

-- The headline numbers. visitors: browsers that loaded the site. users: visitors who did at least one thing.
-- returning: seen on two or more different days.
create or replace view public.card_totals with (security_invoker = true) as
  select count(*) as visitors,
         count(*) filter (where actions > 0) as users,
         count(*) filter (where days_seen >= 2) as returning,
         count(*) filter (where collections_graded > 0) as graded_a_collection,
         coalesce(sum(cards_opened), 0) as cards_opened
  from public.card_people;

-- The same, per day (UTC). new: browsers seen for the first time that day.
create or replace view public.card_daily with (security_invoker = true) as
  with e as (
    select device, name, (received_at at time zone 'utc')::date as day from public.card_events where app is distinct from 'dev'
  ), first as (select device, min(day) as day from e group by device)
  select e.day,
         count(distinct e.device) as visitors,
         count(distinct e.device) filter (where e.name not in ('visit', 'view')) as users,
         count(distinct e.device) filter (where f.day = e.day) as new,
         count(*) filter (where e.name = 'card_view') as cards_opened,
         count(*) filter (where e.name = 'collection_import') as collections_graded
  from e join first f using (device)
  group by e.day order by e.day desc;

-- Where people came from: the ?src= tag on the link they followed, else the referring site, else "direct".
create or replace view public.card_sources with (security_invoker = true) as
  select source,
         count(*) as visitors,
         count(*) filter (where actions > 0) as users,
         count(*) filter (where days_seen >= 2) as returning,
         count(*) filter (where collections_graded > 0) as graded_a_collection
  from public.card_people
  group by source order by users desc, visitors desc;

-- What gets opened and searched most.
create or replace view public.card_top_assets with (security_invoker = true) as
  select props->>'card' as card, count(*) as opens, count(distinct device) as people
  from public.card_events where name = 'card_view' and app is distinct from 'dev'
  group by 1 order by people desc, opens desc;
create or replace view public.card_top_searches with (security_invoker = true) as
  select props->>'q' as q, count(*) as searches, count(distinct device) as people
  from public.card_events where name = 'search' and app is distinct from 'dev'
  group by 1 order by people desc, searches desc;
